import {
  CAPTURE_RATE, applyStrings, canvas2d, cssVar, downloadLines, downloadTranscript, drawPeaks, drawTimeAxis, errorText, fillRow, flash, fmtClock,
  fmtDuration, initControls, itemAt, makeRow, SPEAKER_COLOURS, openMic, rmsLevel, setStatus, showServerInfo, socketUrl, startCapture, wavBlob,
} from "/static/common.js";
import { focusRequest, initFocus, lockFocus } from "/static/focus.js";
import { drawPlayhead, initPlayback } from "/static/playback.js";
import { vocabularyRequest } from "/static/vocabulary.js";

const T = {
  title: "Haas-ja-v1.5 文字起こしデモ", navLongform: "バッチ推論", navRealtime: "リアルタイム",
  pick: "音声ファイルを選択…", mic: "マイクで録音", stopRec: "録音を止めて文字起こし",
  audioLen: "音声の長さ", modelTime: "モデル処理時間", speed: "速度（実時間比）", diarTime: "話者分離",
  empty: "音声ファイルを選ぶ（ここにドロップしても可）か、マイクで録音すると文字起こしが表示されます",
  connected: "接続済み", disconnected: "切断", unavailable: "サーバーに接続できません",
  uploading: "アップロード中", decoding: "音声を読み込み中", transcribing: "文字起こし中", chunks: "チャンク",
  recording: "録音中", recorded: "マイクの録音", micDenied: "マイクを使用できません",
  formatLabel: "形式", download: "文字起こしをダウンロード",
  diarizing: "話者を判定中", assigning: "話者を割り当て中",
  speakersLatency: "オンにすると、話者の判定と話者ごとの読み直しのぶん、処理に時間がかかります。",
  speakersUnavailable: "話者ラベルを付けられませんでした（文字起こしは完了しています）。",
  done: (audio, seconds) => `${audio}の音声を ${seconds} 秒で文字起こししました`,
  doneSpeakers: (seconds) => `（話者分離 ${seconds} 秒）`,
};
applyStrings(T);

const $ = (id) => document.getElementById(id);
const els = {
  status: $("status"), pick: $("pick"), file: $("file"), filename: $("filename"),
  mic: $("mic"), micLabel: $("mic-label"),
  audio: $("s-audio"), modelTime: $("s-model"), speed: $("s-speed"), diarStat: $("t-diar"), diar: $("s-diar"),
  canvas: $("wave"), lanes: $("lanes"), axis: $("axis"), source: document.querySelector(".source"),
  play: $("play"), ptime: $("ptime"), phase: $("phase"), headline: $("headline"),
  transcript: $("transcript"), player: $("player"),
  format: $("format"), download: $("download"),
};

const SLICE = 1 << 18;
const MIC_MAX_SECONDS = 90 * 60;
let ws = null, busy = false, info = null, controlsReady = false, speakersOn = null, modeSelect = null;
let plan = null, doneUntil = 0, lanes = null;
let read = 0, diarized = null;
let pending = [], flushQueued = false;
let chunks = [];
let title = "transcript";
let recording = null;

function drawWave() {
  const [g, w, h] = canvas2d(els.canvas);
  if (!plan) {
    g.fillStyle = cssVar("--rule");
    g.fillRect(0, h / 2, w, 1);
    return;
  }
  const { duration, peaks, chunks } = plan;
  g.fillStyle = cssVar("--green-s");
  for (const [a, b] of chunks) if (b <= doneUntil + 1e-6) g.fillRect((a / duration) * w, 0, ((b - a) / duration) * w, h);
  drawPeaks(g, w, h, peaks, duration, (t) => (t <= doneUntil ? cssVar("--green") : cssVar("--wave")));
  g.fillStyle = cssVar("--rule2");
  for (const [, b] of chunks.slice(0, -1)) g.fillRect(Math.round((b / duration) * w), 0, 1, h);
  drawPlayhead(g, w, h, els.player, duration);
}

function drawLanes() {
  els.lanes.hidden = !lanes;
  if (!lanes || !plan) return;
  const [g, w, h] = canvas2d(els.lanes);
  const speakers = Object.keys(lanes).map(Number).sort((a, b) => a - b);
  const lane = Math.min(8, h / Math.max(1, speakers.length));
  speakers.forEach((speaker, i) => {
    g.fillStyle = cssVar(`--spk${speaker % SPEAKER_COLOURS}`);
    for (const [a, b] of lanes[speaker]) {
      g.fillRect((a / plan.duration) * w, i * lane + 1, Math.max(1, ((b - a) / plan.duration) * w), lane - 2);
    }
  });
}

function drawAxis() {
  if (plan) drawTimeAxis(els.axis, plan.duration);
  else els.axis.replaceChildren();
}
window.addEventListener("resize", () => { drawWave(); drawLanes(); });

function flushRows() {
  flushQueued = false;
  if (!pending.length) return;
  for (const item of pending) {
    const row = makeRow(item.start, item.text, item.marks);
    els.transcript.append(row);
    flash(row);
    chunks[item.index] = { ...item, segments: null, row };
    doneUntil = Math.max(doneUntil, item.end);
  }
  pending = [];
  drawWave();
  els.transcript.scrollTop = els.transcript.scrollHeight;
}

function showProgress() {
  if (!plan) return;
  const total = plan.chunks.length;
  const labelling = read >= total && plan.speakers;
  els.phase.textContent = labelling
    ? `${T.diarizing} ${Math.round((diarized ?? 0) * 100)}%`
    : `${T.transcribing} · ${read} / ${total} ${T.chunks}`;
  els.phase.classList.toggle("busy", labelling);
}

function setBusy(state) {
  busy = state;
  els.pick.disabled = state;
  els.mic.disabled = state && !recording;
  if (speakersOn) speakersOn.disabled = state && !recording;
  lockFocus(state && !recording);
  if (modeSelect) modeSelect.disabled = state && !recording;
}

function handle(msg) {
  if (msg.type === "error") {
    setStatus(els.status, errorText(msg), "error");
    els.phase.textContent = "";
    els.phase.classList.remove("busy");
    setBusy(false);
  } else if (msg.type === "progress") {
    els.phase.textContent = `${T.uploading} ${Math.round((msg.received / msg.total) * 100)}%`;
    if (msg.received >= msg.total) els.phase.textContent = T.decoding;
  } else if (msg.type === "plan") {
    plan = msg;
    doneUntil = 0;
    els.audio.textContent = fmtClock(msg.duration);
    els.phase.textContent = `${T.transcribing} · 0 / ${msg.chunks.length} ${T.chunks}`;
    els.transcript.replaceChildren();
    drawAxis();
    drawWave();
  } else if (msg.type === "chunks") {
    pending.push(...msg.items);
    read = msg.done;
    showProgress();
    if (!flushQueued) { flushQueued = true; requestAnimationFrame(flushRows); }
  } else if (msg.type === "diarizing") {
    diarized = msg.total > 0 ? msg.done / msg.total : 1;
    showProgress();
  } else if (msg.type === "speakers") {
    lanes = msg.lanes;
    drawLanes();
  } else if (msg.type === "segments") {
    flushRows();
    for (const { index, segments } of msg.items) {
      const chunk = itemAt(chunks, index);
      if (!chunk) continue;
      chunk.segments = segments;
      fillRow(chunk.row.lastElementChild, chunk.text, chunk.marks, segments);
    }
    els.phase.textContent = `${T.assigning} · ${msg.done} / ${plan.chunks.length} ${T.chunks}`;
    els.phase.classList.add("busy");
  } else if (msg.type === "notice") {
    if (msg.code === "speakers_unavailable") setStatus(els.status, T.speakersUnavailable, "error");
  } else if (msg.type === "done") {
    flushRows();
    els.phase.classList.remove("busy");
    doneUntil = msg.duration;
    drawWave();
    const asr = msg.timings?.asr ?? 0, diar = msg.timings?.diarization;
    els.modelTime.textContent = asr.toFixed(2);
    els.speed.textContent = asr > 0 ? Math.round(msg.duration / asr).toLocaleString() : "–";
    els.diarStat.hidden = diar == null;
    els.diar.textContent = diar == null ? "–" : diar.toFixed(2);
    els.headline.textContent = T.done(fmtDuration(msg.duration), asr.toFixed(2)) + (diar == null ? "" : T.doneSpeakers(diar.toFixed(2)));
    els.phase.textContent = `${msg.chunks} ${T.chunks}`;
    els.play.disabled = false;
    els.download.disabled = !chunks.some((chunk) => chunk && chunk.text);
    els.canvas.classList.add("seekable");
    els.transcript.classList.add("seekable");
    els.ptime.textContent = `0:00 / ${fmtClock(msg.duration)}`;
    els.transcript.scrollTop = 0;
    setBusy(false);
  }
}

function connect() {
  ws = new WebSocket(socketUrl("/ws/longform"));
  ws.binaryType = "arraybuffer";
  ws.onopen = async () => {
    info = await showServerInfo(els.status, T);
    if (info && !controlsReady) {
      controlsReady = true;
      ({ speakers: speakersOn, mode: modeSelect } = initControls(els.source, info, T.speakersLatency));
      initFocus(els.source, els.source.querySelector(".spacer"), info, speakersOn);
    }
  };
  ws.onclose = () => {
    setStatus(els.status, T.disconnected, "error");
    if (!recording) setBusy(false);
    setTimeout(connect, 1500);
  };
  ws.onmessage = (event) => handle(JSON.parse(event.data));
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function transcribe(file) {
  if (busy || !ws || ws.readyState !== WebSocket.OPEN) return;
  if (info && file.size > info.max_upload_mb * 1e6) {
    setStatus(els.status, errorText({ code: "too_large", mb: info.max_upload_mb }), "error");
    return;
  }
  setBusy(true);
  playback.stop();
  if (els.status.classList.contains("error") && ws.readyState === WebSocket.OPEN) setStatus(els.status, T.connected, "live");
  plan = null;
  lanes = null;
  chunks = [];
  read = 0;
  diarized = null;
  drawWave();
  drawLanes();
  drawAxis();
  els.audio.textContent = els.modelTime.textContent = els.speed.textContent = els.diar.textContent = "–";
  els.diarStat.hidden = true;
  els.headline.textContent = els.ptime.textContent = "";
  els.play.disabled = els.download.disabled = true;
  els.canvas.classList.remove("seekable");
  els.transcript.classList.remove("seekable");
  els.transcript.replaceChildren();
  title = file.name.replace(/\.[^.]+$/, "") || "transcript";
  els.filename.textContent = file.name;
  if (els.player.src.startsWith("blob:")) URL.revokeObjectURL(els.player.src);
  els.player.src = URL.createObjectURL(file);
  const socket = ws;
  const uploading = () => busy && socket === ws && socket.readyState === WebSocket.OPEN;
  const speakers = Boolean(speakersOn && info?.speakers && speakersOn.checked);
  const mode = modeSelect ? modeSelect.value : null;
  socket.send(JSON.stringify({ type: "start", bytes: file.size, speakers, mode, ...vocabularyRequest(), ...focusRequest() }));
  for (let offset = 0; offset < file.size && uploading(); offset += SLICE) {
    const data = await file.slice(offset, offset + SLICE).arrayBuffer();
    while (socket.bufferedAmount > 16 * SLICE && uploading()) await sleep(15);
    if (uploading()) socket.send(data);
  }
}

async function startRecording() {
  if (busy) return;
  const stream = await openMic();
  if (!stream) {
    setStatus(els.status, T.micDenied, "error");
    return;
  }
  const ctx = new AudioContext();
  const frames = [];
  let analyser;
  try {
    ({ analyser } = await startCapture(ctx, ctx.createMediaStreamSource(stream), (pcm) => frames.push(new Int16Array(pcm))));
  } catch (error) {
    stream.getTracks().forEach((t) => t.stop());
    ctx.close();
    setStatus(els.status, String(error), "error");
    return;
  }
  recording = { ctx, stream, frames, analyser, t0: performance.now() };
  setBusy(true);
  els.mic.classList.add("on");
  els.micLabel.textContent = T.stopRec;
  const limit = Math.min(
    MIC_MAX_SECONDS,
    ((info?.max_upload_mb ?? 500) * 1e6 - 44) / (CAPTURE_RATE * 2),
  );
  recording.timer = setInterval(() => {
    const seconds = (performance.now() - recording.t0) / 1000;
    els.phase.textContent = `${T.recording} ${fmtClock(seconds)} · ${Math.round(rmsLevel(analyser) * 300)}`;
    if (seconds >= limit) stopRecording();
  }, 200);
  recording.limit = limit;
}

function stopRecording() {
  const r = recording;
  if (!r) return;
  recording = null;
  clearInterval(r.timer);
  r.stream.getTracks().forEach((t) => t.stop());
  r.ctx.close();
  els.mic.classList.remove("on");
  els.micLabel.textContent = T.mic;
  setBusy(false);
  els.phase.textContent = "";
  let room = Math.floor(r.limit * CAPTURE_RATE);
  const frames = [];
  for (const f of r.frames) {
    if (room <= 0) break;
    frames.push(f.length > room ? f.subarray(0, room) : f);
    room -= f.length;
  }
  if (!frames.length) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    setStatus(els.status, T.disconnected, "error");
    return;
  }
  transcribe(new File([wavBlob(frames)], `${T.recorded}.wav`, { type: "audio/wav" }));
}

els.mic.addEventListener("click", () => (recording ? stopRecording() : startRecording()));

const playback = initPlayback(els, {
  duration: () => (plan ? plan.duration : null),
  ready: () => Boolean(plan) && !busy,
  onTick: drawWave,
});

els.pick.addEventListener("click", () => !busy && els.file.click());
els.download.addEventListener("click", () => {
  const lines = chunks.filter(Boolean).flatMap((c) => downloadLines(c.start, c.end, c.text, c.marks, c.segments));
  downloadTranscript(lines, title, els.format.value);
});
els.file.addEventListener("change", () => {
  if (els.file.files[0]) transcribe(els.file.files[0]);
  els.file.value = "";
});
document.addEventListener("dragover", (event) => event.preventDefault());
document.addEventListener("drop", (event) => {
  event.preventDefault();
  if (event.dataTransfer.files[0]) transcribe(event.dataTransfer.files[0]);
});

drawWave();
connect();
