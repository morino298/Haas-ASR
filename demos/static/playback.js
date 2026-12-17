// Shared audio replay controller for both pages: play/pause button, time readout,
// active-row highlight and auto-scroll, and seeking from a row or the waveform.

import { cssVar, fmtClock } from "/static/common.js";

export function initPlayback({ player, play, ptime, transcript, canvas }, { duration, ready, onTick }) {
  let playingRow = null;

  function seek(seconds) {
    player.currentTime = Math.max(0, seconds);
    player.play();
  }

  function stop() {
    player.pause();
    play.classList.remove("on");
    if (playingRow) playingRow.classList.remove("playing");
    playingRow = null;
  }

  function follow() {
    const t = player.currentTime;
    ptime.textContent = `${fmtClock(t)} / ${fmtClock(duration() ?? (player.duration || 0))}`;
    let current = null;
    for (const row of transcript.querySelectorAll(".row")) {
      if (Number(row.dataset.start) <= t + 0.05) current = row;
      else break;
    }
    if (current !== playingRow) {
      if (playingRow) playingRow.classList.remove("playing");
      playingRow = current;
      if (current) {
        current.classList.add("playing");
        const box = transcript;
        if (current.offsetTop < box.scrollTop || current.offsetTop + current.offsetHeight > box.scrollTop + box.clientHeight) {
          box.scrollTo({ top: current.offsetTop - 12, behavior: "smooth" });
        }
      }
    }
    onTick();
    if (!player.paused) requestAnimationFrame(follow);
  }

  player.addEventListener("play", () => { play.classList.add("on"); requestAnimationFrame(follow); });
  player.addEventListener("pause", () => { play.classList.remove("on"); follow(); });
  play.addEventListener("click", () => (player.paused ? player.play() : player.pause()));
  transcript.addEventListener("click", (event) => {
    const row = event.target.closest(".row");
    if (row && ready()) seek(Number(row.dataset.start));
  });
  canvas.addEventListener("click", (event) => {
    if (!ready()) return;
    const box = canvas.getBoundingClientRect();
    seek(((event.clientX - box.left) / box.width) * duration());
  });
  return { stop };
}

export function drawPlayhead(g, w, h, player, duration) {
  if (player.src && (player.currentTime > 0 || !player.paused)) {
    g.fillStyle = cssVar("--ink");
    g.fillRect(Math.round((player.currentTime / duration) * w) - 1, 0, 2, h);
  }
}
