// Shared helpers for the long-form and real-time pages.

import { formattedText, initVocabulary, vocabularyText } from "/static/vocabulary.js";

const DEFAULT_MODEL = "Haas-ja-v1.5";
const DIARIZER = {
  name: "Nemotron-3-Diarization",
  url: "https://huggingface.co/nvidia/Nemotron-3-Diarization",
  licence: "OpenMDW-1.1",
};

const ERRORS = {
  too_large: (m) => `${m.mb} MB までのファイルを受け付けます。`,
  unreadable: () =>
    hasFfmpeg
      ? "このファイルは音声として読み込めません。WAV、MP3、M4A、FLAC などの音声ファイル（動画ファイルも可）をお試しください。"
      : "このファイルは音声として読み込めません。WAV、FLAC、MP3、OGG 形式をお試しください（M4A や動画ファイルにはサーバー側で ffmpeg が必要です）。",
  failed: "文字起こしできませんでした。別のファイルでお試しください。",
  stopped: "文字起こしが止まりました。もう一度お試しください。",
  bad_request: "リクエストを処理できませんでした。",
};
let hasFfmpeg = true;

export function fmtDuration(seconds) {
  const s = Math.round(seconds), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  if (h) return `${h}時間${m ? m + "分" : ""}`;
  return m ? `${m}分${r ? r + "秒" : ""}` : `${r}秒`;
}

export function errorText(msg) {
  const text = ERRORS[msg.code];
  if (typeof text === "function") {
    try { return text(msg); } catch { return msg.message; }
  }
  return text || msg.message;
}

const HOW_TO = [
  { text: "書き起こした文字は TXT または SRT 形式でダウンロードできます。" },
  {
    feature: "modes",
    text: "「書き方」で、フィラー（えー、あのー など）も書き起こす「逐語」と、フィラーを除いて書く「整文」を切り替えられます。",
  },
  {
    feature: "streaming",
    text: "リアルタイム推論の「方式」では、話すそばから書き進める「ストリーミング」（書いた語はあとから変わりません。遅延の長さを選べ、長いほど正確です）と、話している発話を約 0.25 秒ごとに読み直して下書きを表示し、発話の終わりで確定する「下書きと確定」（ストリーミングより正確）を選べます。カスタム語彙はどちらの方式でも使えます（ストリーミングでは、登録した語にかかる部分が少し遅れて表示されることがあります）。",
  },
  { text: "「カスタム語彙」で、特別に認識させたい語彙の表記と読みを追加すると、モデルがそれらの語彙を認識しやすくなり、登録した表記で表示されます。" },
  {
    feature: "focus",
    text: "「フォーカス」で、ある人だけが話している音声を登録すると、その人の声に絞って書き起こします。ほかの人の声や周りの雑音が多い場面で効果があります（話者ラベルとは同時に使えません）。声の特徴はこのタブの中だけに保持されます。",
  },
  {
    feature: "speakers",
    text: ["「話者ラベル」をオンにすると、NVIDIA の話者分離モデル ", "diarizer", " と組み合わせて、話者ラベルを書き起こしに表示します（その分、処理に少し時間がかかります）。"],
  },
];

const HOW_TO_KEY = "haas-demo-how-to";

export function applyStrings(strings) {
  for (const el of document.querySelectorAll("[data-t]")) {
    if (typeof strings[el.dataset.t] === "string") el.textContent = strings[el.dataset.t];
  }
  document.title = strings.title;
  const title = document.querySelector("header h1");
  if (title && !document.querySelector(".intro")) {
    const intro = document.createElement("div");
    intro.className = "intro";
    const first = document.createElement("p");
    first.id = "intro-summary";
    first.textContent = `これは日本語音声認識モデル ${DEFAULT_MODEL} のデモです。右上のタブで、バッチ推論とリアルタイム推論を切り替えられます。`;
    const fold = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "使い方";
    fold.append(summary);
    const list = document.createElement("ul");
    for (const entry of HOW_TO) {
      const item = document.createElement("li");
      if (entry.feature) item.dataset.feature = entry.feature;
      for (const part of [entry.text].flat()) item.append(part === "diarizer" ? diarizerLink() : part);
      list.append(item);
    }
    fold.append(list);
    try { fold.open = localStorage.getItem(HOW_TO_KEY) === "open"; } catch { /* unavailable */ }
    fold.addEventListener("toggle", () => {
      try { localStorage.setItem(HOW_TO_KEY, fold.open ? "open" : "closed"); } catch { /* unavailable */ }
    });
    intro.append(first, fold);
    title.after(intro);
  }
}

export function setModelName(name) {
  if (!name) return;
  const heading = `${name} 文字起こしデモ`;
  document.title = heading;
  const h1 = document.querySelector("header h1");
  if (h1) h1.textContent = heading;
  const summary = document.getElementById("intro-summary");
  if (summary) {
    summary.textContent = `これは日本語音声認識モデル ${name} のデモです。右上のタブで、バッチ推論とリアルタイム推論を切り替えられます。`;
  }
}

function updateHowTo(info) {
  const available = {
    modes: Boolean(info?.modes?.length),
    streaming: Boolean(info?.streaming),
    focus: Boolean(info?.focus),
    speakers: Boolean(info?.speakers),
  };
  for (const item of document.querySelectorAll(".intro li[data-feature]")) {
    item.hidden = !available[item.dataset.feature];
  }
}

export function setStatus(el, text, kind) {
  el.querySelector("span").textContent = text;
  el.className = "status" + (kind ? " " + kind : "");
}

export async function showServerInfo(el, strings) {
  try {
    const info = await (await fetch("/api/info", { cache: "no-store" })).json();
    if (typeof info.ffmpeg === "boolean") hasFfmpeg = info.ffmpeg;
    setModelName(info.model);
    updateHowTo(info);
    setStatus(el, strings.connected, "live");
    return info;
  } catch {
    setStatus(el, strings.unavailable, "error");
    return null;
  }
}

export function socketUrl(path) {
  return `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`;
}

export function fmtClock(seconds) {
  const s = Math.floor(seconds);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  const mm = h ? String(m).padStart(2, "0") : String(m);
  return (h ? `${h}:` : "") + `${mm}:${String(r).padStart(2, "0")}`;
}

export function canvas2d(canvas) {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const g = canvas.getContext("2d");
  g.scale(dpr, dpr);
  return [g, w, h];
}

export function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function makeRow(start, text, marks = null, segments = null) {
  const row = document.createElement("div");
  const time = document.createElement("time");
  const body = document.createElement("div");
  row.className = "row";
  row.dataset.start = start;
  time.textContent = fmtClock(start);
  fillRow(body, text, marks, segments);
  row.append(time, body);
  return row;
}

export function fillRow(body, text, marks = null, segments = null) {
  body.replaceChildren();
  if (!segments) {
    body.append(vocabularyText(text, marks));
    return;
  }
  for (const segment of segments) {
    const line = document.createElement("p");
    line.className = "line";
    line.append(speakerTag(segment.speaker), vocabularyText(segment.text, segment.marks));
    body.append(line);
  }
}

export const SPEAKER_COLOURS = 8;

export function itemAt(list, index) {
  return Number.isInteger(index) && index >= 0 && index < list.length ? list[index] ?? null : null;
}

const speakerName = (speaker) => (speaker == null ? "話者 ?" : `話者${speaker + 1}`);

export function speakerTag(speaker) {
  const tag = document.createElement("span");
  tag.className = speaker == null ? "spk" : `spk s${speaker % SPEAKER_COLOURS}`;
  tag.textContent = speakerName(speaker);
  return tag;
}

export function downloadLines(start, end, text, marks, segments) {
  if (!segments) return [{ start, end, text: formattedText(text, marks) }];
  return segments.map((s) => ({
    start: s.start ?? start,
    end: s.end ?? end,
    text: `${speakerName(s.speaker)}: ${formattedText(s.text, s.marks)}`,
  }));
}

function diarizerLink() {
  const link = document.createElement("a");
  link.href = DIARIZER.url; link.target = "_blank"; link.rel = "noopener";
  link.textContent = DIARIZER.name;
  return link;
}

export function initControls(toolbar, info, latency) {
  const before = toolbar.querySelector(".spacer");
  initVocabulary(toolbar, before, info);
  const mode = initMode(toolbar, before, info);
  return { mode, speakers: initSpeakers(toolbar, before, info, latency) };
}

const MODE_LABELS = { verbatim: "逐語（フィラーも書く）", intended: "整文（フィラーを除く）" };

function initMode(toolbar, before, info) {
  if (!info?.modes?.length) return null;
  return selectChip(toolbar, before, "書き方", info.modes.map((mode) => [mode, MODE_LABELS[mode] || mode]));
}

export function selectChip(toolbar, before, labelText, options) {
  const chip = document.createElement("label");
  chip.className = "chip";
  const label = document.createElement("span");
  label.textContent = labelText;
  const select = document.createElement("select");
  select.className = "model-select";
  for (const [value, text, selected = false] of options) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = text;
    option.selected = selected;
    select.append(option);
  }
  chip.append(label, select);
  toolbar.insertBefore(chip, before);
  return select;
}

function initSpeakers(toolbar, before, info, latency) {
  const chip = document.createElement("label");
  chip.className = "chip toggle";
  chip.innerHTML = '<input type="checkbox" /><span>話者ラベル</span>';
  chip.title = `NVIDIA の話者分離モデル ${DIARIZER.name}（${DIARIZER.licence}）と組み合わせて、誰が話したかを判定します。${latency}`;
  chip.hidden = !info?.speakers;
  toolbar.insertBefore(chip, before);
  return chip.querySelector("input");
}

export function flash(row) {
  row.classList.add("fresh");
  requestAnimationFrame(() => requestAnimationFrame(() => row.classList.remove("fresh")));
}

export const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
};

export function showState(stateEl, textEl, text, active) {
  textEl.textContent = text;
  stateEl.className = "state" + (active ? " on" : " off");
}

export function drawTimeAxis(axisEl, total) {
  axisEl.replaceChildren();
  const step = [5, 10, 30, 60, 120, 300, 600, 900, 1800, 3600].find((s) => total / s <= 7) || 7200;
  for (let t = 0; t <= total; t += step) {
    const label = document.createElement("span");
    label.style.left = `${(t / total) * 100}%`;
    label.textContent = fmtClock(t);
    if (t === 0) label.className = "first";
    else if (t / total > 0.97) label.className = "last";
    axisEl.append(label);
  }
}

export function drawPeaks(g, w, h, peaks, duration, colour) {
  const step = 3;
  for (let x = 0; x < w; x += step) {
    const i0 = Math.floor((x / w) * peaks.length);
    const i1 = Math.max(i0 + 1, Math.floor(((x + step) / w) * peaks.length));
    let peak = 0;
    for (let i = i0; i < i1 && i < peaks.length; i++) peak = Math.max(peak, peaks[i]);
    const amp = Math.max(1, (peak / 255) * (h / 2 - 4));
    g.fillStyle = colour(((x + step / 2) / w) * duration);
    g.fillRect(x, h / 2 - amp, 2, amp * 2);
  }
}

export function drawLiveAxis(axisEl, windowS, nowLabel) {
  axisEl.replaceChildren();
  for (let s = windowS; s >= 0; s -= 5) {
    const label = document.createElement("span");
    label.style.left = `${((windowS - s) / windowS) * 100}%`;
    label.textContent = s ? `−${s}s` : nowLabel;
    label.className = s === windowS ? "first" : s === 0 ? "last" : "";
    axisEl.append(label);
  }
}

export const CAPTURE_RATE = 16000, CAPTURE_FRAME_MS = 100;

export async function startCapture(ctx, source, onFrame) {
  await ctx.audioWorklet.addModule("/static/capture-worklet.js");
  const node = new AudioWorkletNode(ctx, "capture", {
    processorOptions: { targetRate: CAPTURE_RATE, frameMs: CAPTURE_FRAME_MS },
  });
  node.port.onmessage = (event) => onFrame(event.data);
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 2048;
  source.connect(node);
  source.connect(analyser);
  const silent = ctx.createGain();
  silent.gain.value = 0;
  node.connect(silent).connect(ctx.destination);
  return { node, analyser };
}

export async function openMic() {
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch {
    return null;
  }
}

export function rmsLevel(analyser) {
  const buffer = new Float32Array(analyser.fftSize);
  analyser.getFloatTimeDomainData(buffer);
  let sum = 0;
  for (const x of buffer) sum += x * x;
  return Math.sqrt(sum / buffer.length);
}

export function stampedFrame(pcm) {
  const frame = new Uint8Array(8 + pcm.byteLength);
  new DataView(frame.buffer).setFloat64(0, performance.now(), true);
  frame.set(new Uint8Array(pcm), 8);
  return frame.buffer;
}

export function wavBlob(frames) {
  const samples = frames.reduce((n, f) => n + f.length, 0);
  const view = new DataView(new ArrayBuffer(44));
  const text = (at, str) => [...str].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + samples * 2, true); text(8, "WAVE");
  text(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, CAPTURE_RATE, true); view.setUint32(28, CAPTURE_RATE * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, samples * 2, true);
  return new Blob([view.buffer, ...frames], { type: "audio/wav" });
}

function stamp(seconds, sep) {
  const ms = Math.max(0, Math.round(seconds * 1000));
  const h = Math.floor(ms / 3600000), m = Math.floor((ms % 3600000) / 60000);
  const s = Math.floor((ms % 60000) / 1000), r = ms % 1000;
  const pad = (n, k = 2) => String(n).padStart(k, "0");
  return `${pad(h)}:${pad(m)}:${pad(s)}${sep}${pad(r, 3)}`;
}

export function transcriptFile(lines, format) {
  const kept = lines.filter((line) => line.text);
  if (format === "srt") {
    return kept.map((line, i) =>
      `${i + 1}\n${stamp(line.start, ",")} --> ${stamp(line.end, ",")}\n${line.text}\n`).join("\n");
  }
  return kept.map((line) => `[${stamp(line.start, ".")} - ${stamp(line.end, ".")}] ${line.text}`).join("\n") + "\n";
}

export function downloadTranscript(lines, base, format) {
  const blob = new Blob([transcriptFile(lines, format)], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${base}.${format}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
