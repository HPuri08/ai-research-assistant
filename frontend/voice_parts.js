// Voice mode: plays an answer's speech while it is still being generated. Python adds one of these elements per
// part, with data = {turn, index, audio}; the first one also shows a Stop button. All of them share this queue.

const GAP = 0.25; // seconds between parts: Kokoro trims the pause at the end of each

let queue = null; // {turn, parts, next, playAt, sources, button, stopped}
const seen = new WeakSet();

export default function (component) {
  const { parentElement, data } = component;
  const button = parentElement.querySelector("button");
  if (!data || seen.has(button)) return; // runs again on every rerun
  seen.add(button);
  if (!queue || queue.turn !== data.turn) {
    stop();
    window.dispatchEvent(new Event("ra-stop-speech")); // an answer being read by its Listen button
    queue = { turn: data.turn, parts: [], next: 0, playAt: 0, sources: [], button: null, stopped: false };
  }
  const mine = queue;
  if (data.index === 0) {
    mine.button = button;
    button.onclick = stop;
  }
  add(mine, data);
  return () => mine === queue && stop();
}

for (const name of ["ra-stop-speech", "ra-stop-voice-mode"]) {
  window.addEventListener(name, stop);
}

async function add(q, { index, audio }) {
  const context = (window.raSpeech ??= new AudioContext());
  context.resume();
  const bytes = Uint8Array.from(atob(audio), (c) => c.charCodeAt(0));
  q.parts[index] = await context.decodeAudioData(bytes.buffer);
  while (!q.stopped && q.parts[q.next]) {
    const source = context.createBufferSource();
    source.buffer = q.parts[q.next++];
    source.connect(context.destination);
    q.playAt = Math.max(q.playAt, context.currentTime + 0.05);
    source.start(q.playAt);
    q.playAt += source.buffer.duration + GAP;
    q.sources.push(source);
    source.onended = () => {
      q.sources = q.sources.filter((s) => s !== source);
      if (!q.sources.length) q.button?.classList.remove("playing");
    };
    q.button?.classList.add("playing");
  }
}

function stop() {
  if (!queue || queue.stopped) return;
  queue.stopped = true; // later parts of this answer stay silent
  queue.sources.forEach((s) => s.stop());
}
