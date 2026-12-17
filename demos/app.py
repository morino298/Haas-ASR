"""Local web server for the Haas demos.

    uv sync --group demo
    uv run python -m demos.app --model third-intelligence/Haas-ja-v1.5

then open http://localhost:7860. Two pages share one model:

    /longform   upload or record audio of any length and watch it being transcribed
    /realtime   speak into the microphone, or play a file, and see live captions

Both pages support writing styles (modes), custom vocabulary, Focus mode (target speaker),
and — when the speaker diarization server is running (``demos/diarizer/server.py`` with
``--diarizer-url``) — speaker labels.

The server listens on 127.0.0.1 only. Use ``--host 0.0.0.0`` only on a trusted network.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request, Response, WebSocket
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import RequestResponseEndpoint

from haas_asr.audio import SAMPLE_RATE
from haas_asr.model import resolve_device

from . import audio as demo_audio
from . import focus, longform, realtime, vocabulary
from .inference import (
    ENGINES,
    Refused,
    Transcriber,
    error_payload,
    model_display_name,
)

STATIC = Path(__file__).parent / "static"


async def _enrollment_body(request: Request) -> bytes:
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > focus.MAX_BYTES:
        raise focus.length_refused()
    body = bytearray()
    async for part in request.stream():
        body += part
        if len(body) > focus.MAX_BYTES:
            raise focus.length_refused()
    return bytes(body)


def create_app(
    transcriber: Transcriber,
    model_name: str,
    max_upload_mb: int = 500,
    longform_batch: int = 128,
    diarizer_url: str | None = None,
) -> FastAPI:
    app = FastAPI(title="Haas demos")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    display_name = model_display_name(model_name)

    @app.middleware("http")
    async def no_cache(request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/")
    def home() -> RedirectResponse:
        return RedirectResponse("/longform")

    @app.get("/longform")
    def longform_page() -> FileResponse:
        return FileResponse(STATIC / "longform.html")

    @app.get("/realtime")
    def realtime_page() -> FileResponse:
        return FileResponse(STATIC / "realtime.html")

    @app.get("/api/info")
    def info() -> dict:
        caps = transcriber.capabilities
        return {
            "model": display_name,
            "max_upload_mb": max_upload_mb,
            "modes": caps["modes"],
            "streaming": caps["streaming"],
            "focus": caps["focus"],
            "speakers": diarizer_url is not None,
            "ffmpeg": demo_audio.FFMPEG is not None,
            "vocabulary": {
                "max_words": vocabulary.MAX_WORDS,
                "max_readings": vocabulary.MAX_READINGS,
                "max_chars": vocabulary.MAX_CHARS,
            },
        }

    @app.post("/api/voiceprint")
    async def voiceprint(request: Request) -> JSONResponse:
        if not transcriber.capabilities["focus"]:
            return JSONResponse(error_payload("bad_request", "This model has no focus mode."), 400)
        try:
            body = await _enrollment_body(request)
            audio = focus.enrollment_from_pcm(body)
            found = await transcriber.voiceprint(audio)
        except Refused as refused:
            return JSONResponse(refused.payload, 400)
        return JSONResponse(
            {"voiceprint": found.astype(float).tolist(), "seconds": audio.size / SAMPLE_RATE}
        )

    @app.websocket("/ws/longform")
    async def longform_socket(websocket: WebSocket) -> None:
        await longform.serve(
            websocket,
            transcriber,
            max_upload_bytes=max_upload_mb * 1_000_000,
            longform_batch=longform_batch,
            diarizer_url=diarizer_url,
        )

    @app.websocket("/ws/realtime")
    async def realtime_socket(websocket: WebSocket) -> None:
        await realtime.serve(websocket, transcriber, diarizer_url=diarizer_url)

    return app


def diarizer_ready(url: str, seconds: float) -> bool:
    """Wait up to ``seconds`` for the diarization server at ``url`` to respond on ``/ready``."""
    import httpx

    deadline = time.monotonic() + seconds
    while True:
        try:
            if httpx.get(f"{url.rstrip('/')}/ready", timeout=5, trust_env=False).is_success:
                return True
        except httpx.HTTPError:
            pass
        if time.monotonic() >= deadline:
            return False
        time.sleep(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local web server for the Haas demos")
    parser.add_argument(
        "--model",
        default="third-intelligence/Haas-ja-v1.5",
        help="Hugging Face model id or local .nemo path",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device: auto (cuda -> mps -> cpu), cuda, mps, or cpu",
    )
    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default="fast",
        help="'fast' uses haas_asr.fast (default); 'nemo' uses haas_asr.transcribe",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--max-upload-mb", type=int, default=500)
    parser.add_argument(
        "--longform-batch",
        type=int,
        default=128,
        help="Long-form chunks per model call",
    )
    parser.add_argument(
        "--diarizer-url",
        default=None,
        help="URL of demos.diarizer.server (e.g. http://127.0.0.1:7861) to enable speaker labels",
    )
    parser.add_argument(
        "--diarizer-wait-seconds",
        type=float,
        default=30.0,
        help="Seconds to wait for the diarizer server on startup",
    )
    parser.add_argument("--no-warmup", action="store_true", help="Skip startup model warm-up")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Loading {args.model} on {device} (engine={args.engine})...", flush=True)
    transcriber = Transcriber(
        args.model, device=device, engine=args.engine, batch_hint=args.longform_batch
    )
    if not args.no_warmup:
        print("Warming up model...", flush=True)
        transcriber.warm_up()

    diarizer_url = args.diarizer_url
    if diarizer_url:
        print(f"Checking diarizer at {diarizer_url}...", flush=True)
        if not diarizer_ready(diarizer_url, args.diarizer_wait_seconds):
            print(
                f"Diarizer at {diarizer_url} is not ready; running without speaker labels.",
                flush=True,
            )
            diarizer_url = None

    print(f"Open http://{args.host}:{args.port}", flush=True)
    app = create_app(
        transcriber,
        model_name=args.model,
        max_upload_mb=args.max_upload_mb,
        longform_batch=args.longform_batch,
        diarizer_url=diarizer_url,
    )
    uvicorn.run(app, host=args.host, port=args.port, http="h11", ws="wsproto")


if __name__ == "__main__":
    main()
