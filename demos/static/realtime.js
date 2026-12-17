import {
  CAPTURE_RATE, applyStrings, canvas2d, cssVar, downloadLines, downloadTranscript, errorText, drawLiveAxis, drawPeaks, drawTimeAxis, fillRow, flash,
  fmtClock, initControls, itemAt, selectChip, makeRow, median, SPEAKER_COLOURS, openMic, rmsLevel, setStatus,
  showServerInfo, showState, socketUrl, stampedFrame, startCapture, wavBlob,
} from "/static/common.js";
import { focusOn, focusRequest, initFocus, lockFocus } from "/static/focus.js";
import { drawPlayhead, initPlayback } from "/static/playback.js";
import { vocabularyRequest } from "/static/vocabulary.js";

const T = {
  title: "Haas-ja-v1.5 文字起こしデモ", navLongform: "バッチ推論", navRealtime: "リアルタイム",
  mic: "マイクで話す", pick: "音声ファイルを再生…", stop: "停止",
  delay: "遅延（エンドツーエンド・中央値）", model: "モデル処理", audioLen: "音声の長さ", spkLag: "話者ラベルの遅れ（中央値）",
  idle: "待機中", recording: "録音中", playing: "再生中", stopped: "停止",
  settled: "確定", pending: "認識中", now: "現在",
  formatLabel: "形式", download: "文字起こしをダウンロード",
  empty: "マイクで話すか音声ファイルを再生すると、ここに文字起こしが表示されます",
  connected: "接続済み", disconnected: "切断", unavailable: "サーバーに接続できません", micDenied: "マイクを使用できません",
  unplayable: "この音声ファイルは再生できません。",
  labelling: "話者判定中",
  speakersLatency: "オンにすると、話者は確定した発話に約 1 秒遅れて付き、話者が複数の発話は話者ごとに読み直します。",
  method: "方式", draft: "下書きと確定",
  streamWindow: (ms) => `ストリーミング ${ms} ms`,
  methodStream: (ms) => `ストリーミング：遅延 ${ms} ms で話すそばから書き、書いた語は変わりません`,
  methodDraft: "下書きと確定：約 0.25 秒ごとに下書きを更新し、発話の終わりで確定",
  focused: "（フォーカス：登録した声のみ）",
  speakersUnavailable: "話者ラベルを付けられませんでした（文字起こしは続いています）。",
};
applyStrings(T);

const $ = (id) => document.getElementById(id);
const els = {
  status: $("status"), mic: $("mic"), micLabel: $("mic-label"), pick: $("pick"), pickLabel: $("pick-label"),
  file: $("file"), delay: $("m-delay"), model: $("m-model"), audio: $("m-audio"), canvas: $("wave"),
  axis: $("axis"), state: $("state"), stateText: $("state-text"), transcript: $("transcript"),
  format: $("format"), download: $("download"), spkStat: $("spk-stat"), spk: $("m-spk"), lanes: $("lanes"),
  source: document.querySelector(".source"), method: $("method"), legend: document.querySelector(".legend"),
  play: $("play"), ptime: $("ptime"), player: $("player"),
};

const WINDOW_S = 20, BAR_S = 0.05;
// Speech is coloured as haas_asr.LiveSession tells it from silence (on the page's own
// level samples): FLOOR_MARGIN_DB above the quietest level of the last FLOOR_S, clamped to
// QUIET_DB..LOUD_DB.
const LOUD_DB = 20 * Math.log10(0.012), QUIET_DB = -70, FLOOR_MARGIN_DB = 6, FLOOR_S = 10;
const toDb = (rms) => 20 * Math.log10(Math.max(rms, 1e-10));
let ws = null, running = null, starting = false, info = null, controlsReady = false, speakersOn = null, labelling = false;
let modeSelect = null, windowSelect = null, frameMs = 80;
let unconfirmedStops = 0, stale = 0;
let delays = [], modelTimes = [], levels = [], settleMarks = [], lags = [];
let speakerBins = [];
let phrases = [];
let streamed = false;
let openRow = null;
let title = "realtime";
let taken = null, replay = null;

const elapsed = () => (running ? running.ctx.currentTime - running.t0 : 0);

function setState(key, active) {
  showState(els.state, els.stateText, T[key], active);
}

function drawWave() {
  const [g, w, h] = canvas2d(els.canvas);
  g.fillStyle = cssVar("--rule");
  g.fillRect(0, h / 2, w, 1);
  if (!running && replay) {
    drawPeaks(g, w, h, replay.peaks, replay.duration, () => cssVar("--green"));
    drawPlayhead(g, w, h, els.player, replay.duration);
    return;
  }
  const bars = Math.round(WINDOW_S / BAR_S), step = w / bars, now = elapsed();
  const shown = levels.slice(-bars);
  shown.forEach(([level, speech], i) => {
    const x = w - (shown.length - i) * step;
    const amp = Math.max(1, Math.min(1, level * 7) * (h / 2 - 4));
    g.fillStyle = speech ? cssVar("--green") : cssVar("--wave");
    g.fillRect(x, h / 2 - amp, Math.max(1, step * 0.6), amp * 2);
  });
  g.fillStyle = cssVar("--ink");
  for (const mark of settleMarks) {
    const x = w - ((now - mark) / WINDOW_S) * w;
    if (x >= 0 && x <= w) g.fillRect(Math.round(x), 0, 1.5, h);
  }
  drawLanes(now - WINDOW_S, WINDOW_S);
}

function drawLanes(from, span) {
  els.lanes.hidden = !labelling && !speakerBins.length;
  if (els.lanes.hidden) return;
  const [g, w, h] = canvas2d(els.lanes);
  const heard = speakerBins.reduce((all, { mask }) => all | mask, 0);
  const speakers = [...Array(31).keys()].filter((s) => heard & (1 << s));
  const lane = Math.min(8, h / Math.max(1, speakers.length)), bin = (BAR_S / span) * w;
  const colours = speakers.map((s) => cssVar(`--spk${s % SPEAKER_COLOURS}`));
  for (const { t, mask } of speakerBins) {
    const x = ((t - from) / span) * w;
    if (x + bin < 0 || x > w) continue;
    speakers.forEach((s, row) => {
      if (!(mask & (1 << s))) return;
      g.fillStyle = colours[row];
      g.fillRect(Math.floor(x), row * lane + 1, Math.ceil(bin) + 1, lane - 2);
    });
  }
}

function drawReplayLanes() {
  if (!running && replay) drawLanes(0, replay.duration);
}

function sampleLevel() {
  if (!running) return;
  const rms = rmsLevel(running.analyser), db = toDb(rms);
  const floor = levels.slice(-Math.round(FLOOR_S / BAR_S)).reduce((low, [r]) => Math.min(low, toDb(r)), db);
  levels.push([rms, db >= Math.min(Math.max(floor + FLOOR_MARGIN_DB, QUIET_DB), LOUD_DB)]);
  if (levels.length > 2000) levels.splice(0, 1000);
  els.audio.textContent = fmtClock(elapsed());
  drawWave();
}

function render(from, settled, pending) {
  if (!phrases.length && !openRow && (settled.length || pending)) els.transcript.replaceChildren();
  if (!streamed) for (const old of els.transcript.querySelectorAll(".row.pending")) old.remove();
  settled.forEach((phrase, i) => {
    if (from + i !== phrases.length) return;
    let row = openRow;
    openRow = null;
    if (row) {
      fillRow(row.lastElementChild, phrase.text, phrase.marks);
    } else {
      row = makeRow(phrase.start, phrase.text, phrase.marks);
      els.transcript.append(row);
      if (!streamed) flash(row);
    }
    if (labelling) row.lastElementChild.prepend(waitingTag());
    phrases.push({ ...phrase, segments: null, row });
    if (!streamed) settleMarks.push(elapsed());
  });
  els.download.disabled = running !== null || !phrases.length;
  if (pending && streamed) {
    if (!openRow) {
      openRow = makeRow(pending.start, pending.text, pending.marks);
      els.transcript.append(openRow);
    } else {
      fillRow(openRow.lastElementChild, pending.text, pending.marks);
    }
  } else if (pending) {
    const row = makeRow(pending.start, pending.text, pending.marks);
    row.classList.add("pending");
    els.transcript.append(row);
  } else if (openRow) {
    openRow.remove();
    openRow = null;
  }
  const replaying = !running && replay && (!els.player.paused || els.player.currentTime > 0);
  if (!replaying) els.transcript.scrollTo({ top: els.transcript.scrollHeight, behavior: "smooth" });
}

function clearWaiting() {
  labelling = false;
  for (const tag of els.transcript.querySelectorAll(".spk.waiting")) tag.remove();
}

function waitingTag() {
  const tag = document.createElement("span");
  tag.className = "spk waiting";
  tag.textContent = T.labelling;
  return tag;
}

function initMethod(streaming) {
  if (!streaming) return null;
  frameMs = streaming.frame_ms;
  const [chunk0, right0] = streaming.default;
  const windows = streaming.windows.map(([chunk, right]) => [
    `${chunk}:${right}`, T.streamWindow((chunk + right) * frameMs), chunk === chunk0 && right === right0,
  ]);
  const toolbar = els.source;
  const select = selectChip(toolbar, toolbar.querySelector(".spacer"), T.method, [...windows, ["draft", T.draft]]);
  const legend = () => { els.legend.hidden = select.value !== "draft"; };
  select.addEventListener("change", legend);
  legend();
  return select;
}

function chosenMethod() {
  if (!windowSelect) return [null, ""];
  if (windowSelect.value === "draft") return [null, T.methodDraft];
  const pair = windowSelect.value.split(":").map(Number);
  return [pair, T.methodStream((pair[0] + pair[1]) * frameMs)];
}

function handle(msg) {
  if (msg.type === "stopped") unconfirmedStops = Math.max(0, unconfirmedStops - 1);
  if (stale) {
    if (msg.type === "stopped") stale -= 1;
    return;
  }
  if (msg.type === "error") {
    setStatus(els.status, errorText(msg), "error");
    stop({ replay: false });
  } else if (msg.type === "update") {
    render(msg.from ?? 0, msg.phrases, msg.pending);
    if (msg.latency) {
      const { stamp, model_ms: modelMs } = msg.latency;
      requestAnimationFrame(() => {
        delays.push(performance.now() - stamp);
        modelTimes.push(modelMs);
        if (delays.length > 60) { delays.shift(); modelTimes.shift(); }
        els.delay.textContent = Math.round(median(delays.slice(-20)));
        els.model.textContent = Math.round(median(modelTimes.slice(-20)));
      });
    }
  } else if (msg.type === "segments") {
    for (const { index, segments } of msg.items) {
      const phrase = itemAt(phrases, index);
      if (!phrase) continue;
      phrase.segments = segments;
      fillRow(phrase.row.lastElementChild, phrase.text, phrase.marks, segments);
    }
  } else if (msg.type === "labels") {
    (msg.active || []).forEach((mask, i) => mask && speakerBins.push({ t: msg.from + (i * msg.bin_ms) / 1000, mask }));
    lags.push(msg.lag_ms);
    if (lags.length > 60) lags.shift();
    els.spk.textContent = Math.round(median(lags.slice(-20)));
    drawReplayLanes();
  } else if (msg.type === "notice") {
    if (msg.code === "speakers_unavailable") {
      setStatus(els.status, T.speakersUnavailable, "error");
      clearWaiting();
    }
  } else if (msg.type === "stopped") {
    els.download.disabled = !phrases.length;
    clearWaiting();
    drawReplayLanes();
  }
}

function connect() {
  ws = new WebSocket(socketUrl("/ws/realtime"));
  ws.binaryType = "arraybuffer";
  ws.onopen = async () => {
    unconfirmedStops = stale = 0;
    info = await showServerInfo(els.status, T);
    if (info && !controlsReady) {
      controlsReady = true;
      ({ speakers: speakersOn, mode: modeSelect } = initControls(els.source, info, T.speakersLatency));
      windowSelect = initMethod(info.streaming);
      initFocus(els.source, els.source.querySelector(".spacer"), info, speakersOn);
    }
  };
  ws.onclose = () => {
    setStatus(els.status, T.disconnected, "error");
    stop();
    setTimeout(connect, 1500);
  };
  ws.onmessage = (event) => handle(JSON.parse(event.data));
}

async function start(file, name, via = file ? "pick" : "mic") {
  if (!ws || ws.readyState !== WebSocket.OPEN || running || starting) return;
  starting = true;
  els.play.disabled = true;
  try {
    await capture(file, name, via);
  } finally {
    starting = false;
    els.play.disabled = !replay;
  }
}

async function capture(file, name, via) {
  playback.stop();
  const ctx = new AudioContext();
  let source, stream = null, node, analyser, media = null;
  let early = [];
  try {
    if (file) {
      media = new Audio();
      media.src = URL.createObjectURL(file);
      media.onerror = () => unplayable(media);
      source = ctx.createMediaElementSource(media);
      source.connect(ctx.destination);
      media.onended = () => setTimeout(() => running && running.media === media && stop(), 900);
    } else {
      stream = await openMic();
      if (!stream) throw new Error(T.micDenied);
      source = ctx.createMediaStreamSource(stream);
    }
    ({ node, analyser } = await startCapture(ctx, source, (pcm) => {
      if (early) { if (early.length < 50) early.push(pcm); return; }
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(stampedFrame(pcm));
        taken.push(new Int16Array(pcm));
      }
    }));
  } catch (error) {
    releaseMedia(media);
    stream?.getTracks().forEach((t) => t.stop());
    ctx.close();
    setStatus(els.status, error.message || String(error), "error");
    return;
  }

  if (ws.readyState !== WebSocket.OPEN) {
    releaseMedia(media);
    stream?.getTracks().forEach((t) => t.stop());
    ctx.close();
    return;
  }
  clearReplay();
  taken = [];
  labelling = Boolean(speakersOn && info?.speakers && speakersOn.checked);
  const words = vocabularyRequest();
  const [streamWindow, method] = chosenMethod();
  const mode = modeSelect ? modeSelect.value : null;
  stale = unconfirmedStops;
  ws.send(JSON.stringify({ type: "start", speakers: labelling, mode, window: streamWindow, ...words, ...focusRequest() }));
  els.method.textContent = method + (focusOn() ? T.focused : "");
  streamed = streamWindow !== null;
  openRow = null;
  els.legend.hidden = streamed;
  for (const pcm of early) {
    ws.send(stampedFrame(pcm));
    taken.push(new Int16Array(pcm));
  }
  const sentEarly = early.length;
  early = null;
  els.download.disabled = true;
  delays = []; modelTimes = []; levels = []; settleMarks = []; phrases = []; lags = []; speakerBins = [];
  els.spkStat.hidden = !labelling;
  els.spk.textContent = "–";
  if (speakersOn) speakersOn.disabled = true;
  lockFocus(true);
  for (const select of [modeSelect, windowSelect]) if (select) select.disabled = true;
  title = (name || "").replace(/\.[^.]+$/, "") || "realtime";
  els.delay.textContent = els.model.textContent = "–";
  els.transcript.replaceChildren();
  running = { ctx, node, stream, source, media, analyser, t0: ctx.currentTime - sentEarly * 0.1 };
  running.timer = setInterval(sampleLevel, BAR_S * 1000);
  for (const [key, button, label] of controls()) {
    if (key === via) {
      button.classList.add("on");
      label.textContent = T.stop;
    } else {
      button.disabled = true;
    }
  }
  setState(file ? "playing" : "recording", true);
  media?.play().catch(() => unplayable(media));
}

function controls() {
  return [["mic", els.mic, els.micLabel], ["pick", els.pick, els.pickLabel]];
}

function unplayable(media) {
  if (running?.media !== media) return;
  setStatus(els.status, T.unplayable, "error");
  stop({ replay: false });
}

function releaseMedia(media) {
  if (!media) return;
  media.onended = media.onerror = null;
  media.pause();
  if (media.src.startsWith("blob:")) URL.revokeObjectURL(media.src);
  media.removeAttribute("src");
  media.load();
}

function stop({ replay: offer = true } = {}) {
  const r = running;
  running = null;
  if (!r) return;
  const frames = taken;
  taken = null;
  clearInterval(r.timer);
  releaseMedia(r.media);
  r.node.port.onmessage = null;
  r.node.disconnect();
  r.stream?.getTracks().forEach((track) => track.stop());
  r.ctx.close();
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "stop" }));
    unconfirmedStops += 1;
  }
  for (const [key, button, label] of controls()) {
    button.classList.remove("on");
    button.disabled = false;
    label.textContent = T[key];
  }
  if (speakersOn) speakersOn.disabled = false;
  lockFocus(false);
  for (const select of [modeSelect, windowSelect]) if (select) select.disabled = false;
  els.download.disabled = !phrases.length;
  if (!ws || ws.readyState !== WebSocket.OPEN) clearWaiting();
  setState("stopped", false);
  if (offer && frames?.length) showReplay(frames);
}

function showReplay(frames) {
  const samples = frames.reduce((n, f) => n + f.length, 0);
  replay = { duration: samples / CAPTURE_RATE, peaks: framePeaks(frames, samples) };
  els.player.src = URL.createObjectURL(wavBlob(frames));
  els.play.hidden = els.ptime.hidden = false;
  els.play.disabled = false;
  els.ptime.textContent = `${fmtClock(0)} / ${fmtClock(replay.duration)}`;
  els.canvas.classList.add("seekable");
  els.transcript.classList.add("seekable");
  drawTimeAxis(els.axis, replay.duration);
  drawWave();
  drawReplayLanes();
}

function clearReplay() {
  playback.stop();
  replay = null;
  if (els.player.src.startsWith("blob:")) URL.revokeObjectURL(els.player.src);
  els.player.removeAttribute("src");
  els.player.load();
  els.play.hidden = els.ptime.hidden = true;
  els.canvas.classList.remove("seekable");
  els.transcript.classList.remove("seekable");
  drawLiveAxis(els.axis, WINDOW_S, T.now);
}

function framePeaks(frames, samples, bins = 1600) {
  const n = Math.min(bins, samples), peaks = new Float32Array(n);
  let i = 0, b = 0, next = Math.ceil(samples / n);
  for (const frame of frames) {
    for (let k = 0; k < frame.length; k++, i++) {
      while (i >= next) next = Math.ceil((++b + 1) * samples / n);
      const a = Math.abs(frame[k]);
      if (a > peaks[b]) peaks[b] = a;
    }
  }
  const top = Float32Array.from(peaks).sort()[Math.min(n - 1, Math.floor(n * 0.995))] || 1;
  return Uint8Array.from(peaks, (p) => Math.min(255, (p / top) * 255));
}

const playback = initPlayback(els, {
  duration: () => replay?.duration ?? null,
  ready: () => Boolean(replay) && !running && !starting,
  onTick: drawWave,
});

els.mic.addEventListener("click", () => (running ? stop() : start(null, "realtime")));
els.pick.addEventListener("click", () => (running ? stop() : els.file.click()));
els.download.addEventListener("click", () => {
  const lines = phrases.flatMap((p) => downloadLines(p.start, p.end, p.text, p.marks, p.segments));
  downloadTranscript(lines, title, els.format.value);
});
els.file.addEventListener("change", () => {
  const file = els.file.files[0];
  if (file) start(file, file.name);
  els.file.value = "";
});
window.addEventListener("resize", () => { drawWave(); drawReplayLanes(); });
drawLiveAxis(els.axis, WINDOW_S, T.now);
drawWave();
connect();
