// Text-to-speech and audio feedback. Speech synthesis happens through the
// browser/OS voice engine; nothing is sent to this app's server (there is none).

let audioCtx = null;

export function initAudio() {
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  if (audioCtx.state === "suspended") audioCtx.resume();
}

export function beep(freq = 880, duration = 0.08, gain = 0.15) {
  if (!audioCtx) return;
  const osc = audioCtx.createOscillator();
  const g = audioCtx.createGain();
  osc.type = "sine";
  osc.frequency.value = freq;
  g.gain.setValueAtTime(gain, audioCtx.currentTime);
  g.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + duration);
  osc.connect(g).connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + duration);
}

export function chime() {
  beep(660, 0.1);
  setTimeout(() => beep(990, 0.15), 110);
}

export function buzz() {
  beep(220, 0.25, 0.2);
}

const state = { voiceURI: null, rate: 1 };

export function setVoice(voiceURI) {
  state.voiceURI = voiceURI;
}

export function setRate(rate) {
  state.rate = rate;
}

export function getVoices() {
  return speechSynthesis.getVoices();
}

function pickVoice() {
  const voices = speechSynthesis.getVoices();
  if (state.voiceURI) {
    const v = voices.find((v) => v.voiceURI === state.voiceURI);
    if (v) return v;
  }
  return (
    voices.find((v) => v.lang.startsWith("en") && v.localService) ||
    voices.find((v) => v.lang.startsWith("en")) ||
    null
  );
}

export function speak(text, { interrupt = true } = {}) {
  return new Promise((resolve) => {
    if (!("speechSynthesis" in window)) return resolve();
    if (interrupt) speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    const v = pickVoice();
    if (v) u.voice = v;
    u.rate = state.rate;
    u.onend = resolve;
    u.onerror = resolve;
    speechSynthesis.speak(u);
    // Safety net: some engines drop onend.
    setTimeout(resolve, 1000 + text.length * 120);
  });
}
