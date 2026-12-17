// Custom vocabulary panel, request payload, and transcript highlighting ("marks").

const KEY = "haas-demo-vocabulary";
const SPLIT = /\s*[、,，/／]\s*/;
let limits = { max_words: 100, max_readings: 5, max_chars: 40 };
let words = []; // [{ write, read }]
let enabled = true;

const T = {
  chip: "カスタム語彙", title: "カスタム語彙",
  hint: "固有名詞や専門用語を登録すると、認識されやすくなり、登録した表記で表示されます。",
  how: "表記（表示したい形）と、読み（モデルが書きそうな形。カタカナ・ひらがな・ローマ字、複数は「、」で区切る）を入れて「追加」。次の文字起こしから使われます。",
  word: "表記（例: Haas）", reading: "読み（任意・例: ハース、ハウス）", add: "追加", clear: "すべて削除",
  update: "更新", cancel: "キャンセル", edit: "クリックで編集",
  empty: "まだ登録されていません", remove: "削除", use: "使う", off: "オフ",
  offHint: "オフの間は、登録した語を使わずに文字起こしします（登録は残ります）。",
  full: (n) => `登録できるのは ${n} 語までです`,
  readings: (n) => `読みは ${n} つまでです`,
  long: (n) => `表記と読みは ${n} 文字までです`,
};

const readingsOf = (read) => (typeof read === "string" ? read : "").split(SPLIT).map((r) => r.trim()).filter(Boolean);

function save() {
  try { localStorage.setItem(KEY, JSON.stringify({ words, enabled })); } catch { /* unavailable */ }
}

function load() {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || "{}");
    const list = Array.isArray(saved) ? saved : saved.words;
    if (Array.isArray(list)) {
      words = list.filter((w) => typeof w?.write === "string" && w.write.trim())
        .map((w) => ({ write: w.write, read: readingsOf(w.read).join("、") }));
    }
    if (saved.enabled === false) enabled = false;
  } catch { /* start empty */ }
}

const PANEL = `
  <div class="vocab-head"><b id="vocab-title"></b><span id="vocab-hint"></span>
    <label class="chip toggle vocab-on"><input type="checkbox" id="vocab-on" /><span id="vocab-use"></span></label></div>
  <p class="vocab-how" id="vocab-how"></p>
  <form class="vocab-add" id="vocab-form" autocomplete="off">
    <input id="vocab-word" aria-label="written form" />
    <input id="vocab-reading" aria-label="readings" />
    <button class="chip primary" id="vocab-add" type="submit"></button>
    <button class="chip" id="vocab-cancel" type="button" hidden></button>
  </form>
  <ul class="vocab-list" id="vocab-list"></ul>
  <div class="vocab-foot"><span class="vocab-note" id="vocab-note"></span><span class="spacer"></span>
    <button class="vocab-clear" id="vocab-clear" type="button" hidden></button></div>`;

export function initVocabulary(toolbar, before, info) {
  if (info?.vocabulary) limits = info.vocabulary;
  load();
  words = words.slice(0, limits.max_words);
  const chip = document.createElement("button");
  chip.className = "chip";
  chip.type = "button";
  chip.setAttribute("aria-expanded", "false");
  toolbar.insertBefore(chip, before);
  const panel = document.createElement("div");
  panel.className = "vocab-panel";
  panel.hidden = true;
  panel.innerHTML = PANEL;
  toolbar.append(panel);
  const $ = (id) => panel.querySelector(`#vocab-${id}`);
  const els = {
    form: $("form"), word: $("word"), reading: $("reading"), add: $("add"), list: $("list"), note: $("note"),
    clear: $("clear"), on: $("on"), cancel: $("cancel"),
  };
  els.cancel.textContent = T.cancel;
  let editing = null;
  $("use").textContent = T.use;
  $("title").textContent = T.title;
  $("hint").textContent = T.hint;
  $("how").textContent = T.how;
  els.word.placeholder = T.word;
  els.reading.placeholder = T.reading;
  els.add.textContent = T.add;
  els.clear.textContent = T.clear;

  const problem = (write, readings) =>
    readings.length > limits.max_readings ? T.readings(limits.max_readings)
      : [write, ...readings].some((x) => x.length > limits.max_chars) ? T.long(limits.max_chars) : "";

  const render = () => {
    els.list.replaceChildren(...words.map((word, index) => {
      const item = document.createElement("li");
      const text = document.createElement("span");
      text.className = "vocab-word";
      text.title = T.edit;
      text.tabIndex = 0;
      text.setAttribute("role", "button");
      text.onclick = () => startEditing(index);
      text.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); startEditing(index); } };
      item.classList.toggle("editing", index === editing);
      text.setAttribute("aria-pressed", String(index === editing));
      text.textContent = word.write;
      if (word.read) {
        const read = document.createElement("small");
        read.textContent = word.read;
        text.append(read);
      }
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "×";
      remove.title = remove.ariaLabel = `${T.remove}: ${word.write}`;
      remove.onclick = () => {
        words.splice(index, 1);
        if (editing === index) stopEditing();
        else if (editing !== null && editing > index) editing -= 1;
        changed();
      };
      item.append(text, remove);
      return item;
    }));
    els.list.dataset.empty = T.empty;
    els.clear.hidden = !words.length;
    const full = words.length >= limits.max_words;
    const issue = problem(els.word.value.trim(), readingsOf(els.reading.value));
    const blocked = full && editing === null;
    els.word.disabled = els.reading.disabled = blocked;
    els.add.disabled = blocked || Boolean(issue) || !els.word.value.trim();
    els.add.textContent = editing === null ? T.add : T.update;
    els.cancel.hidden = editing === null;
    const off = !enabled && words.length > 0;
    els.note.textContent = issue || (blocked ? T.full(limits.max_words) : off ? T.offHint : "");
    els.note.classList.toggle("info", !issue && !blocked);
    els.on.checked = enabled;
    panel.classList.toggle("off", !enabled);
    const count = enabled ? `${words.length}` : `${words.length}・${T.off}`;
    chip.textContent = words.length ? `${T.chip}（${count}）` : T.chip;
    chip.classList.toggle("set", enabled && words.length > 0);
  };
  const changed = () => { save(); render(); };

  els.form.addEventListener("submit", (event) => {
    event.preventDefault();
    const write = els.word.value.trim();
    const readings = readingsOf(els.reading.value);
    if (!write || problem(write, readings)) return;
    const word = { write, read: readings.join("、") };
    const same = words.findIndex((w, i) => w.write === write && i !== editing);
    if (editing !== null) {
      words[editing] = word;
      if (same >= 0) words.splice(same, 1);
      editing = null;
    } else if (same >= 0) {
      words[same] = word;
    } else if (words.length < limits.max_words) {
      words.push(word);
    } else {
      return;
    }
    els.word.value = els.reading.value = "";
    changed();
    focusForm();
  });

  function startEditing(index) {
    if (index === editing) return;
    editing = index;
    els.word.value = words[index].write;
    els.reading.value = words[index].read;
    render();
    focusForm();
  }
  function stopEditing() {
    editing = null;
    els.word.value = els.reading.value = "";
  }
  function cancelEditing() {
    stopEditing();
    render();
    focusForm();
  }
  function focusForm() {
    (els.word.disabled ? els.list.querySelector(".vocab-word") : els.word)?.focus();
  }
  els.cancel.addEventListener("click", cancelEditing);
  els.form.addEventListener("keydown", (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === "Escape" && editing !== null) cancelEditing();
  });
  els.word.addEventListener("input", render);
  els.reading.addEventListener("input", render);
  els.clear.addEventListener("click", () => { words = []; stopEditing(); changed(); });
  els.on.addEventListener("change", () => { enabled = els.on.checked; changed(); });
  chip.addEventListener("click", () => {
    panel.hidden = !panel.hidden;
    chip.setAttribute("aria-expanded", String(!panel.hidden));
    if (!panel.hidden) focusForm();
  });
  render();
}

export function vocabularyRequest() {
  return enabled && words.length ? { vocabulary: words.map((w) => ({ text: w.write, readings: readingsOf(w.read) })) } : {};
}

function utf16(text, marks) {
  if (!marks?.length || !/[\uD800-\uDFFF]/.test(text)) return marks || [];
  const at = [0];
  for (const c of text) at.push(at[at.length - 1] + c.length);
  return marks.map(([start, end, write]) => [at[start] ?? text.length, at[end] ?? text.length, write]);
}

function pieces(text, marks) {
  const out = [];
  let at = 0;
  for (const [start, end, write] of utf16(text, marks).filter((m) => m[1] > m[0]).sort((a, b) => a[0] - b[0])) {
    if (start < at) continue;
    if (start > at) out.push(text.slice(at, start));
    out.push({ write });
    at = end;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

export function vocabularyText(text, marks) {
  const fragment = document.createDocumentFragment();
  for (const piece of pieces(text ?? "", marks)) {
    if (typeof piece === "string") { fragment.append(piece); continue; }
    const mark = document.createElement("mark");
    mark.className = "vocab";
    mark.textContent = piece.write;
    fragment.append(mark);
  }
  return fragment;
}

export function formattedText(text, marks) {
  return pieces(text ?? "", marks).map((piece) => (typeof piece === "string" ? piece : piece.write)).join("");
}
