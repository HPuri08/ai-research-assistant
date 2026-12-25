// Microphone button for the Ask tab's chat box. Click to record; it stops by itself once you stop speaking
// (or on a second click) and sends Python a base64 16 kHz mono 16-bit WAV as the "audio" trigger.
// "problem" is triggered instead when there is nothing to send: blocked | no_mic | insecure | no_speech | failed.

const SAMPLE_RATE = 16000;
const SILENCE_MS = 1800; // a pause this long after speech ends the recording
const NO_SPEECH_MS = 8000; // give up if nobody speaks
const MAX_MS = 120000;
const TICK_MS = 50;
const MIN_SPEECH_MS = 200; // ignore clicks and knocks
const MIN_LEVEL = 0.01; // quietest level (RMS) that can count as speech

const states = new WeakMap(); // one per mounted button; the function below runs again on every rerun

export default function (component) {
  const { parentElement, setTriggerValue } = component;
  const button = parentElement.querySelector("button");
  let state = states.get(button);
  if (!state) {
    state = { stop: null, starting: false, mounted: true };
    states.set(button, state);
    button.onclick = () => (state.stop ? state.stop(true) : record(button, state));
  }
  state.send = setTriggerValue;
  state.mounted = true;
  return () => {
    state.mounted = false;
    state.stop?.(false);
  };
}

async function record(button, state) {
  if (state.starting) return;
  if (!navigator.mediaDevices?.getUserMedia) return state.send("problem", "insecure");
  state.starting = true;
  // Browsers only let a page start sound after a click, so get ready here to speak the answer (voice_parts.js).
  window.raSpeech ??= new AudioContext();
  window.raSpeech.resume();
  window.dispatchEvent(new Event("ra-stop-speech")); // see speaker_button.js
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch (err) {
    return state.send("problem", err.name === "NotAllowedError" ? "blocked" : "no_mic");
  } finally {
    state.starting = false;
  }
  if (!state.mounted) return stream.getTracks().forEach((t) => t.stop());

  const context = new AudioContext();
  const analyser = context.createAnalyser();
  analyser.fftSize = 2048;
  context.createMediaStreamSource(stream).connect(analyser);
  const samples = new Float32Array(analyser.fftSize);

  const recorder = new MediaRecorder(stream);
  const chunks = [];
  let keep = true;
  recorder.ondataavailable = (e) => chunks.push(e.data);
  recorder.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop()); // turns off the browser's recording indicator
    try {
      if (keep) state.send("audio", await toWavBase64(new Blob(chunks), context));
    } catch (err) {
      console.error("mic_button:", err);
      state.send("problem", "failed");
    } finally {
      context.close();
    }
  };

  const started = performance.now();
  let last = started;
  let lastSpeech = started;
  let speechMs = 0;
  // Background level: drops at once to the quietest moment, rises slowly. So a noisy room raises the bar for
  // what counts as speech, and the short gaps between words keep long sentences from doing the same.
  let floor = 0.003;
  const timer = setInterval(() => {
    const now = performance.now();
    analyser.getFloatTimeDomainData(samples);
    const level = Math.sqrt(samples.reduce((sum, x) => sum + x * x, 0) / samples.length);
    floor = Math.max(0.002, Math.min(level, floor * 1.02));
    if (level > Math.max(MIN_LEVEL, floor * 3)) {
      speechMs += now - last;
      lastSpeech = now;
    }
    last = now;
    button.style.setProperty("--level", Math.min(1, level * 8).toFixed(2));

    const heard = speechMs >= MIN_SPEECH_MS;
    if (heard && now - lastSpeech > SILENCE_MS) state.stop(true);
    else if (!heard && now - started > NO_SPEECH_MS) {
      state.stop(false);
      state.send("problem", "no_speech");
    } else if (now - started > MAX_MS) state.stop(true);
  }, TICK_MS);

  state.stop = (send) => {
    state.stop = null;
    clearInterval(timer);
    keep = send;
    setRecording(button, false);
    recorder.stop();
  };
  recorder.start();
  setRecording(button, true);
}

function setRecording(button, on) {
  button.classList.toggle("recording", on);
  button.title = on ? "Listening… stops when you stop speaking (click to stop now)" : "Ask by voice";
  button.setAttribute("aria-label", button.title);
  button.setAttribute("aria-pressed", String(on));
}

async function toWavBase64(blob, context) {
  const audio = await context.decodeAudioData(await blob.arrayBuffer());
  const offline = new OfflineAudioContext(1, Math.ceil(audio.duration * SAMPLE_RATE), SAMPLE_RATE);
  const source = offline.createBufferSource();
  source.buffer = audio;
  source.connect(offline.destination);
  source.start();
  const pcm = (await offline.startRendering()).getChannelData(0);

  const view = new DataView(new ArrayBuffer(44 + pcm.length * 2));
  const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF");
  view.setUint32(4, 36 + pcm.length * 2, true);
  text(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, SAMPLE_RATE, true);
  view.setUint32(28, SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, pcm.length * 2, true);
  pcm.forEach((x, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x)) * 32767, true));

  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(new Blob([view]));
  });
}
