// Focus mode panel: enroll a target speaker from microphone or audio file, compute
// their voiceprint via POST /api/voiceprint, and attach it to subsequent recordings.

import { CAPTURE_RATE, errorText, openMic, startCapture, wavBlob } from "/static/common.js";

const T = {
  chip: "フォーカス", title: "フォーカス",
  hint: "登録した人の声に絞って書き起こします。ほかの人の声や周りの雑音が多い場面で効果があります。",
  how: (min, max) => `その人だけが話している音声を ${min}〜${max} 秒の範囲で登録してください。登録した音声は声の特徴を計算するためだけに使われ、サーバーには残りません（声の特徴はこのタブの中だけに保持されます）。`,
  mic: "マイクで登録", recordingMic: (s) => `録音中… ${s} 秒（クリックで終了）`, file: "ファイルから登録…",
  listen: "聞く", stop: "停止", clear: "削除", use: "使う", on: "オン", off: "オフ",
  none: "まだ登録されていません",
  registered: (what, seconds) => `登録済み：${what}（${seconds.toFixed(1)} 秒）`,
  fromMic: "マイクの録音",
  working: "声を登録しています…",
  cut: (max) => `最初の ${max} 秒を使いました。`,
  speakersOff: "フォーカス中は話者ラベルを使えません",
  micDenied: "マイクを使用できません",
  unreadable: "この音声ファイルは読み込めません。",
  tooLarge: (mb, max) => `${mb} MB までのファイルを選んでください（最初の ${max} 秒までを使います）。`,
  failed: "登録できませんでした。もう一度お試しください。",
};
const ERRORS = {
  enrollment_length: (m) => `${m.min_seconds}〜${m.max_seconds} 秒の音声を登録してください。`,
  enrollment_silent: "声が聞こえません。もう一度お試しください。",
};
const MAX_FILE_BYTES = 30_000_000;

let capability = null;
let registered = null; // {voiceprint, what, seconds, listen: url}
let enabled = true;
let locked = false;
let speakers = null;
let speakersWereOn = false;
let render = () => {};
let abandon = () => {};

export function initFocus(toolbar, before, info, speakersBox) {
  speakers = speakersBox;
  capability = info?.focus || null;
  if (!capability) return;
  const chip = document.createElement("button");
  chip.className = "chip";
  chip.type = "button";
  chip.setAttribute("aria-expanded", "false");
  toolbar.insertBefore(chip, before);
  const panel = document.createElement("div");
  panel.className = "vocab-panel focus-panel";
  panel.hidden = true;
  panel.innerHTML = `
    <div class="vocab-head"><b></b><span class="focus-hint"></span>
      <label class="chip toggle vocab-on"><input type="checkbox" /><span></span></label></div>
    <p class="vocab-how"></p>
    <div class="vocab-add focus-add">
      <button class="chip primary focus-mic" type="button"><i></i><span></span></button>
      <button class="chip dashed focus-file" type="button"></button>
      <input type="file" accept="audio/*,video/*" hidden />
    </div>
    <div class="vocab-foot"><span class="focus-state"></span>
      <button class="chip focus-listen" type="button" hidden></button>
      <span class="vocab-note focus-note"></span><span class="spacer"></span>
      <button class="vocab-clear focus-clear" type="button" hidden></button></div>`;
  toolbar.append(panel);
  const q = (selector) => panel.querySelector(selector);
  const els = {
    on: q(".vocab-on input"), mic: q(".focus-mic"), micLabel: q(".focus-mic span"), file: q(".focus-file"),
    input: q("input[type=file]"), state: q(".focus-state"), listen: q(".focus-listen"),
    note: q(".focus-note"), clear: q(".focus-clear"),
  };
  q(".vocab-head b").textContent = T.title;
  q(".focus-hint").textContent = T.hint;
  q(".vocab-on span").textContent = T.use;
  q(".vocab-how").textContent = T.how(capability.min_seconds, capability.max_seconds);
  els.file.textContent = T.file;
  els.clear.textContent = T.clear;
  let mic = null;
  let preparing = false;
  let working = false;
  let player = null;

  const note = (text, infoMsg = false) => {
    els.note.textContent = text;
    els.note.classList.toggle("info", infoMsg);
  };

  render = () => {
    const busy = locked || working || preparing;
    els.mic.disabled = busy && !mic;
    els.mic.classList.toggle("on", Boolean(mic));
    if (!mic) els.micLabel.textContent = T.mic;
    els.file.disabled = els.clear.disabled = busy || Boolean(mic);
    els.on.disabled = locked;
    els.state.textContent = working ? T.working
      : registered ? T.registered(registered.what, registered.seconds) : T.none;
    els.listen.hidden = !registered;
    els.listen.disabled = Boolean(mic) || preparing;
    els.listen.textContent = player ? T.stop : T.listen;
    els.listen.classList.toggle("on", Boolean(player));
    els.clear.hidden = !registered;
    els.on.checked = enabled;
    panel.classList.toggle("off", !enabled);
    const active = Boolean(enabled && registered);
    chip.textContent = registered ? `${T.chip}（${enabled ? T.on : T.off}）` : T.chip;
    chip.classList.toggle("set", active);
    if (speakers && !locked) {
      if (active && speakers.checked) [speakers.checked, speakersWereOn] = [false, true];
      if (!active && speakersWereOn) [speakers.checked, speakersWereOn] = [true, false];
    }
    if (speakers) {
      speakers.disabled = locked || active;
      speakers.parentElement.title = active ? T.speakersOff : speakers.parentElement.dataset.title || "";
    }
  };

  async function register(body, what, listen) {
    working = true;
    note("");
    render();
    let kept = false;
    try {
      const response = await fetch("/api/voiceprint", {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: new Blob(body),
      });
      const result = await response.json().catch(() => null);
      if (!response.ok || !Array.isArray(result?.voiceprint)) {
        const text = result && ERRORS[result.code];
        note(typeof text === "function" ? text(result) : text || (result?.message ? errorText(result) : T.failed));
        return false;
      }
      forget();
      registered = { voiceprint: result.voiceprint, what, seconds: result.seconds, listen };
      enabled = kept = true;
      return true;
    } catch {
      note(T.failed);
      return false;
    } finally {
      if (!kept && listen?.startsWith("blob:")) URL.revokeObjectURL(listen);
      working = false;
      render();
    }
  }

  function forget() {
    stopListening();
    if (registered?.listen?.startsWith("blob:")) URL.revokeObjectURL(registered.listen);
    registered = null;
  }

  async function startMic() {
    stopListening();
    preparing = true;
    note("");
    render();
    let ctx = null, stream = null, take = null;
    try {
      ctx = new AudioContext();
      stream = await openMic();
      if (!stream) return note(T.micDenied);
      const frames = [];
      try {
        await startCapture(ctx, ctx.createMediaStreamSource(stream), (pcm) => frames.push(new Int16Array(pcm)));
      } catch {
        return note(T.micDenied);
      }
      if (!locked) take = { ctx, stream, frames };
    } finally {
      preparing = false;
      if (!take) {
        stream?.getTracks().forEach((t) => t.stop());
        ctx?.close();
      }
      render();
    }
    if (!take) return;
    const t0 = performance.now();
    mic = take;
    take.timer = setInterval(() => {
      const left = Math.max(0, Math.ceil(capability.max_seconds - (performance.now() - t0) / 1000));
      els.micLabel.textContent = T.recordingMic(left);
      if (!left) stopMic();
    }, 200);
    render();
    els.micLabel.textContent = T.recordingMic(capability.max_seconds);
  }

  function stopMic(keep = true) {
    const m = mic;
    if (!m) return;
    mic = null;
    clearInterval(m.timer);
    m.stream.getTracks().forEach((t) => t.stop());
    m.ctx.close();
    render();
    if (!keep) return;
    const samplesMax = capability.max_seconds * CAPTURE_RATE;
    const frames = [];
    let total = 0;
    for (const f of m.frames) {
      if (total >= samplesMax) break;
      frames.push(f.length > samplesMax - total ? f.subarray(0, samplesMax - total) : f);
      total += f.length;
    }
    register(frames, T.fromMic, URL.createObjectURL(wavBlob(frames)));
  }

  async function fromFile(file) {
    if (file.size > MAX_FILE_BYTES) {
      return note(T.tooLarge(MAX_FILE_BYTES / 1e6, capability.max_seconds));
    }
    let audio;
    preparing = true;
    note("");
    render();
    try {
      const decoder = new OfflineAudioContext(1, 1, CAPTURE_RATE);
      const buffer = await decoder.decodeAudioData(await file.arrayBuffer());
      audio = new Float32Array(buffer.length);
      for (let c = 0; c < buffer.numberOfChannels; c++) {
        const channel = buffer.getChannelData(c);
        for (let i = 0; i < audio.length; i++) audio[i] += channel[i] / buffer.numberOfChannels;
      }
    } catch {
      return note(T.unreadable);
    } finally {
      preparing = false;
      render();
    }
    if (locked) return;
    const max = capability.max_seconds * CAPTURE_RATE;
    const cut = audio.length > max;
    const pcm = new Int16Array(Math.min(audio.length, max));
    for (let i = 0; i < pcm.length; i++) {
      const s = Math.max(-1, Math.min(1, audio[i]));
      pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    if (await register([pcm], file.name, URL.createObjectURL(wavBlob([pcm]))) && cut) {
      note(T.cut(capability.max_seconds), true);
    }
  }

  els.mic.addEventListener("click", () => (mic ? stopMic() : startMic()));
  els.file.addEventListener("click", () => els.input.click());
  els.input.addEventListener("change", () => {
    const file = els.input.files[0];
    els.input.value = "";
    if (file) fromFile(file);
  });
  function stopListening() {
    if (!player) return;
    player.pause();
    player = null;
    render();
  }

  els.listen.addEventListener("click", () => {
    if (player) return stopListening();
    if (!registered) return;
    const playing = new Audio(registered.listen);
    const done = () => { if (player === playing) stopListening(); };
    for (const event of ["ended", "error", "pause"]) playing.addEventListener(event, done);
    player = playing;
    render();
    playing.play().catch(done);
  });
  els.clear.addEventListener("click", () => { forget(); note(""); render(); });
  els.on.addEventListener("change", () => { enabled = els.on.checked; render(); });
  chip.addEventListener("click", () => {
    panel.hidden = !panel.hidden;
    if (panel.hidden) stopListening();
    chip.setAttribute("aria-expanded", String(!panel.hidden));
  });
  if (speakers) speakers.parentElement.dataset.title = speakers.parentElement.title;
  abandon = () => { stopMic(false); stopListening(); };
  render();
}

export function lockFocus(state) {
  if (state) abandon();
  locked = state;
  render();
}

export function focusRequest() {
  return focusOn() ? { speaker: registered.voiceprint } : {};
}

export function focusOn() {
  return Boolean(capability && enabled && registered);
}
