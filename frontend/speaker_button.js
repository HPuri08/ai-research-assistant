// "Listen" button under an answer. Python generates the speech in parts: this asks for part n with the "want"
// trigger, gets it back in `data`, and plays the parts back to back while fetching the next ones.

const AHEAD = 2; // parts to have ready beyond the one playing; more would waste work if the user stops

const GAP = 0.25; // seconds between parts: Kokoro trims the pause at the end of each

const states = new WeakMap(); // one per mounted button; the function below runs again on every rerun
let context = null; // shared with the mic button and voice_parts.js
let playing = null; // only one answer is read at a time

export default function (component) {
  const { parentElement, setTriggerValue, data } = component;
  const button = parentElement.querySelector("button");
  let state = states.get(button);
  if (!state) {
    state = { button, active: false, parts: [], total: null, request: 0, waiting: null, sources: [] };
    states.set(button, state);
    button.onclick = () => (state.active ? stop(state) : start(state));
  }
  state.send = setTriggerValue;
  if (data && state.waiting && data.request === state.waiting.request) receive(state, data);
  return () => stop(state);
}

// The mic button sends this, so a recording does not pick up the voice.
window.addEventListener("ra-stop-speech", () => playing && stop(playing));

function start(state) {
  if (playing) stop(playing);
  playing = state;
  window.dispatchEvent(new Event("ra-stop-voice-mode"));
  context = window.raSpeech ??= new AudioContext();
  context.resume(); // allowed because this runs inside the click
  Object.assign(state, { active: true, next: 0, ended: 0, playAt: 0, sources: [] });
  show(state, "Preparing…");
  state.slow = setTimeout(() => {
    if (state.active && !state.next) show(state, "Preparing… (the first time also downloads the voice)");
  }, 8000);
  pump(state);
}

function stop(state) {
  state.active = false;
  state.waiting = null;
  clearTimeout(state.slow);
  state.sources.forEach((s) => {
    s.onended = null;
    s.stop();
  });
  state.sources = [];
  if (playing === state) playing = null;
  show(state, null);
}

// Schedule every part that is ready, then ask for the next one if little is left to play.
function pump(state) {
  while (state.active && state.parts[state.next]) {
    const source = context.createBufferSource();
    source.buffer = state.parts[state.next++];
    source.connect(context.destination);
    state.playAt = Math.max(state.playAt, context.currentTime + 0.05);
    source.start(state.playAt);
    state.playAt += source.buffer.duration + GAP;
    source.onended = () => {
      state.ended++;
      if (state.ended === state.total) stop(state);
      else pump(state);
    };
    state.sources.push(source);
    show(state, "Stop");
  }
  const more = state.total === null || state.next < state.total;
  if (state.active && more && !state.waiting && state.next - state.ended <= AHEAD) {
    state.waiting = { part: state.next, request: `${Date.now()}-${++state.request}` };
    state.send("want", state.waiting);
  }
}

async function receive(state, data) {
  const { part } = state.waiting;
  state.waiting = null;
  if (data.error || !data.parts) return stop(state); // Python shows the message
  try {
    const bytes = Uint8Array.from(atob(data.audio), (c) => c.charCodeAt(0));
    state.parts[part] = await context.decodeAudioData(bytes.buffer);
    state.total = data.parts;
  } catch (err) {
    console.error("speaker_button:", err);
    return stop(state);
  }
  if (state.active) pump(state);
}

function show(state, label) {
  state.button.classList.toggle("active", label !== null);
  state.button.classList.toggle("loading", label !== null && label !== "Stop");
  state.button.querySelector("span").textContent = label ?? "Listen";
  state.button.setAttribute("aria-label", label === null ? "Read this answer aloud" : `${label} (click to stop)`);
}
