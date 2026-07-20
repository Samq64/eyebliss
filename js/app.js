import words from "./words.js";
import { createLandmarker, extractFrame, GazeMapper, tuneFromSamples, MIRROR_MAP, DIGIT_ANGLE } from "./gaze.js";
import * as speech from "./speech.js";

// Register the PWA service worker — except on localhost. Its cache-first
// strategy would otherwise serve stale files during local development,
// including a phone reaching the dev server over USB port-forwarding (which
// also sees the origin as localhost). Any SW left over from earlier is
// unregistered so it can't keep serving the cache.
const isLocalhost = ["localhost", "127.0.0.1", "::1"].includes(location.hostname);
if ("serviceWorker" in navigator && !isLocalhost) {
  navigator.serviceWorker.register("./sw.js");
} else if ("serviceWorker" in navigator) {
  navigator.serviceWorker.getRegistrations().then((rs) => rs.forEach((r) => r.unregister()));
}
localStorage.removeItem("eyebliss.calibration.v1"); // from a previous design

// ---------------------------------------------------------------------------
// Settings

const SETTINGS_KEY = "eyebliss.settings.v1";

const settings = Object.assign(
  {
    dwellMs: 700,
    reach: 0.6,
    speakDigits: true,
    mirror: false,
    headComp: true,
    diag: false,
    facing: "environment",
    deviceId: null,
    rate: 1,
    voiceURI: null,
  },
  JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}"),
);

function saveSettings() {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
}

// ---------------------------------------------------------------------------
// DOM

const $ = (id) => document.getElementById(id);
const video = $("video");
const overlay = $("overlay");
const octx = overlay.getContext("2d");
const statusEl = $("status");
const output = $("output");
const digitFlash = $("digitFlash");
const slots = [...document.querySelectorAll("#codeSlots span")];

// ---------------------------------------------------------------------------
// State

const mapper = new GazeMapper();
mapper.headComp = settings.headComp;
let landmarker = null;
let mode = "track"; // track | tune | test
let running = false;

const code = [];
let lastWord = null;

let armed = true;
let candidate = null;
let candidateStart = 0;
let candHits = 0; // frames matching the candidate since candidateStart
let candTotal = 0; // classified frames since candidateStart
let lastFrame = null;
let lastResult = null; // {cls, x, y, m}
let blinkStart = null;
let eyesClosed = false;
let faceAbsentSince = null; // when the face was first lost, for auto-recenter
const AUTO_RECENTER_MS = 3000; // absence past this = a transfer → recenter

let tuneCapture = null; // {active, frames: []}
let calibCapture = null; // {active, frames: []} for full calibration
let testResolver = null;

const DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight"];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const fmt = (v) => (v >= 0 ? "+" : "") + v.toFixed(2); // signed 2-dp, for diagnostics

// Implicit calibration: labeled samples are collected in the observer frame the
// classifier works in. In self (mirror) mode the reported/committed digit is
// the user's own — e.g. their "4" is the observer's "5" — so convert back
// through MIRROR_MAP before using DIGIT_ANGLE. Partner/rear mode is already
// observer-frame, so this is a no-op there.
const observerDigit = (userDigit) => (settings.mirror ? MIRROR_MAP[userDigit] : userDigit);
// Buffer of {d, rx, ry} for the digits of the in-progress code, and the raw
// vector captured at the last commit (used by the accuracy test). A code that
// resolves to a real word confirms its digits were right → free calibration.
let pendingSamples = [];
let lastCommitVec = null;

function setStatus(text, kind = "ok") {
  statusEl.textContent = text;
  statusEl.dataset.kind = kind;
}

// ---------------------------------------------------------------------------
// Camera

async function startCamera() {
  const constraints = {
    audio: false,
    video: settings.deviceId
      ? { deviceId: { exact: settings.deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
      : { facingMode: settings.facing, width: { ideal: 1280 }, height: { ideal: 720 } },
  };
  const stream = await navigator.mediaDevices.getUserMedia(constraints);
  video.srcObject = stream;
  await new Promise((r) => (video.onloadedmetadata = r));
  await video.play();
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
  $("videoWrap").style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  applyMirror();
  mapper.resetCenterLock(); // new camera/angle → re-find the resting gaze
  await populateCameraList();
}

function stopCamera() {
  video.srcObject?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
}

async function populateCameraList() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    const sel = $("cameraSelect");
    sel.innerHTML = "";
    for (const c of cams) {
      const opt = document.createElement("option");
      opt.value = c.deviceId;
      opt.textContent = c.label || `Camera ${sel.length + 1}`;
      sel.appendChild(opt);
    }
    const current = video.srcObject?.getVideoTracks()[0]?.getSettings().deviceId;
    if (current) sel.value = current;
  } catch {
    /* device list is optional */
  }
}

function applyMirror() {
  video.classList.toggle("mirrored", settings.mirror);
}

async function requestWakeLock() {
  try {
    if ("wakeLock" in navigator) await navigator.wakeLock.request("screen");
  } catch {
    /* not critical */
  }
}
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && running) requestWakeLock();
});

// ---------------------------------------------------------------------------
// Frame loop

function scheduleNext() {
  if (!running) return;
  // Prefer ticking on new camera frames, but race a timer watchdog so the
  // loop survives a stalled stream (camera hiccup, backgrounded tab, ...).
  let fired = false;
  const tick = () => {
    if (fired) return;
    fired = true;
    onFrame();
  };
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    video.requestVideoFrameCallback(() => tick());
    setTimeout(tick, 250);
  } else {
    requestAnimationFrame(() => tick());
  }
}

let lastTs = 0;

function onFrame() {
  if (!running) return;
  const now = performance.now();
  if (video.readyState >= 2 && now > lastTs) {
    lastTs = now;
    let frame = null;
    try {
      const result = landmarker.detectForVideo(video, now);
      frame = extractFrame(result, video.videoWidth, video.videoHeight);
    } catch (e) {
      console.error(e);
    }
    lastFrame = frame;
    processFrame(frame, now);
    drawOverlay(frame);
  }
  scheduleNext();
}

function processFrame(frame, now) {
  if (!frame) {
    if (faceAbsentSince === null) faceAbsentSince = now;
    lastResult = null;
    // Cancel any in-progress blink gesture — losing the face mid-blink must
    // not register as a long blink when tracking resumes.
    eyesClosed = false;
    blinkStart = null;
    updateStatus();
    return;
  }
  // Face just came back. A long absence means the person was away — most
  // likely lifted out and helped back into the chair — so their resting pose
  // has shifted; auto-recenter so calibration stays valid without anyone
  // touching the phone. A brief flicker (turning to talk) is ignored.
  if (faceAbsentSince !== null) {
    const gone = now - faceAbsentSince;
    faceAbsentSince = null;
    if (gone > AUTO_RECENTER_MS && mode === "track") recenter(true);
  }

  if (mode === "calib") {
    // Capture head-corrected gaze. Gate on eye *openness*, not the blink
    // blendshape: looking down — especially on a laptop, where the camera sits
    // above the eyeline — lowers the lids and reads as a blink, which would
    // reject every down-gaze frame and make digit 7 (straight down) fail to
    // calibrate. Openness rejects only a genuine full blink. Runs before the
    // blink/closed handling below so that handling can't preempt it.
    if (calibCapture?.active && Math.max(frame.openA, frame.openB) > 0.08) {
      calibCapture.frames.push(mapper.correctedGaze(frame, now));
    }
    updateStatus();
    return;
  }

  const closed = frame.blink > 0.55 || (frame.openA < 0.09 && frame.openB < 0.09);
  if (closed) {
    if (!eyesClosed) {
      eyesClosed = true;
      blinkStart = now;
    }
    updateStatus();
    return; // no gaze classification while eyes are closed
  }
  if (eyesClosed) {
    eyesClosed = false;
    const dur = now - (blinkStart || now);
    blinkStart = null;
    if (dur > 400) candidateStart = now; // long blink pauses dwell
    if (mode === "track") handleBlinkGesture(dur);
  }

  if (mode === "tune") {
    if (tuneCapture?.active && frame.blink < 0.3) tuneCapture.frames.push(frame);
    updateStatus();
    return;
  }

  lastResult = mapper.classify(frame, settings.reach, now);
  // Self mode: report digits in the user's own frame (4 = their right),
  // the mirror image of the observer-view eyes.svg convention.
  if (settings.mirror) lastResult.cls = MIRROR_MAP[lastResult.cls];

  // Hysteresis: a candidate must stay the same for the dwell time. Momentary
  // flickers to "?" don't reset it; a different digit or center does.
  const cls = lastResult.cls;
  if (cls !== candidate && cls !== "?") {
    candidate = cls;
    candidateStart = now;
    candHits = 0;
    candTotal = 0;
  }
  if (candidate) {
    candTotal++;
    if (cls === candidate) candHits++;
  }

  if (!armed) {
    if (candidate === "C" && now - candidateStart >= 250) {
      armed = true;
      speech.beep(520, 0.04, 0.07); // subtle "ready" tick
    }
  } else if (candidate && candidate !== "C" && cls === candidate && mapper.stable) {
    // Commit only if the gaze truly dominated the dwell window — a glance
    // that merely book-ends it (drifting through "?" in between) is noise.
    if (now - candidateStart >= settings.dwellMs && candHits / Math.max(candTotal, 1) >= 0.6) {
      commitDigit(candidate);
      candidate = null;
    }
  }
  updateStatus();
}

function dwellProgress(now) {
  if (!armed || !candidate || candidate === "C" || candidate === "?") return null;
  return { digit: candidate, frac: Math.min(1, (now - candidateStart) / settings.dwellMs) };
}

function updateStatus() {
  if (!lastFrame) return setStatus("No face in view", "warn");
  if (eyesClosed) return setStatus("Eyes closed…", "ok");
  if (lastFrame.turn > 0.4) return setStatus("Turn to face the camera", "warn");
  if (mode === "tune") return setStatus("Fine-tuning…", "active");
  if (mode === "calib") return setStatus("Calibrating…", "active");
  if (!mapper.stable) return setStatus("Finding their center…", "active");
  if (!lastResult) return setStatus("Tracking…", "ok");
  const g = lastResult.cls;
  if (!armed) return setStatus("Back to center…", "ok");
  if (g === "C") return setStatus("Ready", "ok");
  if (g === "?") return setStatus("Tracking…", "ok");
  setStatus(`Looking toward ${g}`, "active");
}

// ---------------------------------------------------------------------------
// Digit entry

function commitDigit(d) {
  armed = false;
  speech.beep(880, 0.08);
  flashDigit(d);
  mapper.saveGains(); // a deliberate selection is a good moment to persist the learned range
  // Uncorrected gaze vector at the moment of commit — the raw input implicit
  // calibration learns from, in the observer frame.
  const vec = lastResult && lastResult.rx !== undefined ? { rx: lastResult.rx, ry: lastResult.ry } : null;
  if (testResolver) {
    lastCommitVec = vec;
    const r = testResolver;
    testResolver = null;
    r(d);
    return;
  }
  if (mode !== "track") return;
  code.push(d);
  if (vec) pendingSamples.push({ d, rx: vec.rx, ry: vec.ry });
  renderSlots();
  if (settings.speakDigits && code.length < 4) speech.speak(DIGIT_WORDS[+d]);
  if (code.length === 4) finishWord();
}

function flashDigit(d) {
  digitFlash.textContent = d;
  digitFlash.classList.remove("show");
  void digitFlash.offsetWidth; // restart animation
  digitFlash.classList.add("show");
}

function renderSlots() {
  slots.forEach((s, i) => {
    s.textContent = code[i] ?? "·";
    s.classList.toggle("filled", i < code.length);
  });
}

async function finishWord() {
  const key = code.join("");
  const word = words[key];
  const samples = pendingSamples.slice();
  code.length = 0;
  pendingSamples = [];
  setTimeout(renderSlots, 900);
  if (word) {
    // A valid word means the four digits were almost certainly correct (a
    // wrong glance usually yields no word), so use them as ground-truth
    // samples for the implicit affine calibration. Skipped once a full
    // prototype model exists — the explicit calibration owns the mapping then,
    // and we keep it frozen rather than letting it drift during use.
    if (!mapper.hasModel) for (const s of samples) mapper.addSample(observerDigit(s.d), s.rx, s.ry);
    lastWord = word;
    output.textContent = word;
    addHistory(key, word);
    speech.chime();
    await sleep(250);
    speech.speak(word);
  } else {
    output.textContent = `No word for ${key}`;
    speech.buzz();
    await sleep(250);
    speech.speak(`Code ${key.split("").join(" ")} not found`);
  }
}

function handleBlinkGesture(dur) {
  if (dur >= 2500) {
    if (code.length) {
      code.length = 0;
      pendingSamples = [];
      renderSlots();
      speech.buzz();
      speech.speak("Cleared");
    }
  } else if (dur >= 700) {
    backspace();
  }
}

function backspace() {
  if (!code.length) return;
  code.pop();
  pendingSamples.pop();
  renderSlots();
  speech.beep(330, 0.12);
  speech.speak("Deleted");
}

function addHistory(key, word) {
  const li = document.createElement("li");
  const span = document.createElement("span");
  li.textContent = word;
  span.textContent = key;
  li.appendChild(span);
  li.title = "Tap to speak again";
  li.addEventListener("click", () => speech.speak(word));
  $("list").prepend(li);
  $("historyCard").hidden = false;
}

// ---------------------------------------------------------------------------
// Overlay: reach ring, digit sectors, live gaze dot

function drawOverlay(frame) {
  const W = overlay.width, H = overlay.height;
  octx.clearRect(0, 0, W, H);
  if (!frame || eyesClosed) return;
  const mir = settings.mirror ? -1 : 1;
  const cx = settings.mirror ? W - frame.eyesMid.x : frame.eyesMid.x;
  const cy = frame.eyesMid.y;
  const R = frame.eyeSpan * 1.1; // reach threshold radius on screen
  const now = performance.now();
  const prog = dwellProgress(now);
  const fontPx = Math.max(18, R * 0.34);

  // Reach ring
  octx.beginPath();
  octx.arc(cx, cy, R, 0, 2 * Math.PI);
  octx.strokeStyle = "rgba(255,255,255,0.25)";
  octx.lineWidth = Math.max(1.5, R * 0.02);
  octx.stroke();

  // Digits at their sector centers, just outside the ring
  octx.textAlign = "center";
  octx.textBaseline = "middle";
  for (const [d, ang] of Object.entries(DIGIT_ANGLE)) {
    const rad = (ang * Math.PI) / 180;
    const x = cx + mir * Math.cos(rad) * R * 1.35;
    const y = cy - Math.sin(rad) * R * 1.35;
    // In self mode the drawn position is mirrored, so the label must be the
    // mirrored digit too — the "4" the user sees sits on their right.
    const label = settings.mirror ? MIRROR_MAP[d] : d;
    const active = lastResult?.cls === label;
    octx.font = `${active ? "bold " : ""}${fontPx}px system-ui, sans-serif`;
    octx.fillStyle = active ? "#4cc2ff" : "rgba(255,255,255,0.9)";
    octx.strokeStyle = "rgba(0,0,0,0.75)";
    octx.lineWidth = 3;
    octx.strokeText(label, x, y);
    octx.fillText(label, x, y);
    if (prog && prog.digit === label) {
      octx.beginPath();
      octx.arc(x, y, fontPx * 0.85, -Math.PI / 2, -Math.PI / 2 + prog.frac * 2 * Math.PI);
      octx.strokeStyle = "#4cc2ff";
      octx.lineWidth = Math.max(3, fontPx * 0.12);
      octx.stroke();
    }
  }

  // Live tracking numbers for troubleshooting (Settings → diagnostics).
  if (settings.diag && lastResult) {
    const lines = [
      `x ${lastResult.x >= 0 ? "+" : ""}${lastResult.x.toFixed(2)}  y ${lastResult.y >= 0 ? "+" : ""}${lastResult.y.toFixed(2)}  m ${lastResult.m.toFixed(2)}${lastResult.gated ? "  blink" : ""}`,
      `gain x ${lastResult.gains.x.toFixed(2)}  up ${lastResult.gains.up.toFixed(2)}  dn ${lastResult.gains.dn.toFixed(2)}`,
      `ctr ${lastResult.center.x >= 0 ? "+" : ""}${lastResult.center.x.toFixed(2)} ${lastResult.center.y >= 0 ? "+" : ""}${lastResult.center.y.toFixed(2)}  ${lastResult.stable ? "locked" : "locking…"}`,
      // Head pose: Δ is the deviation from resting posture that gets compensated.
      `head yaw ${fmt(frame.headYaw)} pit ${fmt(frame.headPitch)}  Δ ${fmt(frame.headYaw - lastResult.head.yaw)} ${fmt(frame.headPitch - lastResult.head.pitch)}${settings.headComp ? "" : "  off"}`,
    ];
    octx.font = `${Math.max(13, W * 0.022)}px ui-monospace, monospace`;
    octx.textAlign = "left";
    octx.textBaseline = "top";
    lines.forEach((line, i) => {
      const y = 8 + i * Math.max(17, W * 0.028);
      octx.fillStyle = "rgba(0,0,0,0.6)";
      octx.fillRect(6, y - 2, octx.measureText(line).width + 10, Math.max(17, W * 0.028));
      octx.fillStyle = "#9fe7ff";
      octx.fillText(line, 11, y);
    });
    octx.textAlign = "center";
    octx.textBaseline = "middle";
  }

  // Live gaze dot: crosses the ring exactly when a digit can register.
  if (lastResult && !lastResult.gated) {
    const m = Math.min(lastResult.m / settings.reach, 1.4);
    const ang = Math.atan2(-lastResult.y, lastResult.x);
    const gx = cx + mir * Math.cos(ang) * m * R;
    const gy = cy - Math.sin(ang) * m * R;
    octx.beginPath();
    octx.arc(gx, gy, Math.max(5, R * 0.09), 0, 2 * Math.PI);
    octx.fillStyle = lastResult.cls !== "C" && lastResult.cls !== "?" ? "#4cc2ff" : "#fff";
    octx.globalAlpha = 0.9;
    octx.fill();
    octx.globalAlpha = 1;
  }

  // Center marker: green when armed (ready for the next digit)
  octx.beginPath();
  octx.arc(cx, cy, Math.max(3.5, R * 0.05), 0, 2 * Math.PI);
  octx.fillStyle = armed ? "#35d07f" : "rgba(255,255,255,0.4)";
  octx.fill();
}

// ---------------------------------------------------------------------------
// Optional fine-tune (5 poses, ~15 s, saved on this device)

const TUNE_STEPS = [
  { k: "C", label: "●", prompt: "Look straight at the camera" },
  { k: "4", label: "4", prompt: "Look toward four" },
  { k: "5", label: "5", prompt: "Look toward five" },
  { k: "1", label: "1", prompt: "Look up, toward one" },
  { k: "7", label: "7", prompt: "Look down, toward seven" },
];

let tuneAborted = false;

async function runTune() {
  const dialog = $("tuneDialog");
  mode = "tune";
  tuneAborted = false;
  $("tuneIntro").hidden = false;
  $("tuneStep").hidden = true;
  $("tuneResult").hidden = true;
  $("tuneStart").hidden = false;
  if (!dialog.open) dialog.showModal();

  await new Promise((resolve) => {
    $("tuneStart").onclick = resolve;
    $("tuneCancel").onclick = () => { tuneAborted = true; resolve(); };
  });
  if (tuneAborted) return endTune(dialog);

  $("tuneIntro").hidden = true;
  $("tuneStep").hidden = false;
  $("tuneStart").hidden = true;
  const progress = $("tuneProgress");

  const byPose = {};
  for (let i = 0; i < TUNE_STEPS.length && !tuneAborted; i++) {
    const step = TUNE_STEPS[i];
    progress.value = i;
    let ok = false;
    for (let attempt = 0; attempt < 3 && !ok && !tuneAborted; attempt++) {
      $("tuneBig").textContent = step.label;
      $("tuneText").textContent = step.prompt + (attempt ? " — once more, hold steady" : "");
      await speech.speak(step.prompt + (attempt ? ". Once more." : ""));
      await sleep(400);
      if (tuneAborted) break;
      tuneCapture = { active: true, frames: [] };
      $("tuneBig").classList.add("capturing");
      await sleep(1500);
      tuneCapture.active = false;
      $("tuneBig").classList.remove("capturing");
      if (tuneCapture.frames.length >= 5) {
        byPose[step.k] = tuneCapture.frames;
        speech.beep(990, 0.07);
        ok = true;
      } else {
        speech.buzz();
      }
    }
    if (!ok && !tuneAborted) {
      $("tuneResult").textContent =
        "Couldn't see the eyes well enough. Check lighting and distance, then try again.";
      $("tuneResult").hidden = false;
      $("tuneStep").hidden = true;
      await speech.speak("Tuning failed. Check lighting and try again.");
      return endTune(dialog);
    }
  }
  tuneCapture = null;
  if (tuneAborted) return endTune(dialog);

  progress.value = TUNE_STEPS.length;
  const params = tuneFromSamples(byPose);
  $("tuneStep").hidden = true;
  $("tuneResult").hidden = false;
  if (params) {
    mapper.saveTune(params);
    $("tuneResult").textContent = "Tuned! This is remembered on this device.";
    speech.chime();
    await speech.speak("Tuning complete.");
  } else {
    $("tuneResult").textContent =
      "The eye movements were too small to measure — tuning was not applied. The default mapping is still active.";
    await speech.speak("Tuning not applied.");
  }
  updateTuneState();
  $("tuneCancel").textContent = "Done";
  await new Promise((resolve) => ($("tuneCancel").onclick = resolve));
  endTune(dialog);
}

function endTune(dialog) {
  tuneCapture = null;
  $("tuneCancel").textContent = "Cancel";
  dialog.close();
  mode = "track";
  resetDwell();
}

function updateTuneState() {
  $("tuneState").textContent = mapper.tuned ? "Tuned ✓" : "";
  $("tuneResetBtn").hidden = !mapper.tuned;
}

function resetDwell() {
  armed = true;
  candidate = null;
  candidateStart = performance.now();
  candHits = 0;
  candTotal = 0;
}

// ---------------------------------------------------------------------------
// One-time calibration (9 board positions + center → per-person model)

// Prompt each of the nine digits plus center. The digit shown is the one the
// person sees on their board; setModel is fed the observer-frame label so the
// model round-trips through the same MIRROR_MAP the classifier uses.
const CALIB_STEPS = [
  { k: "C", label: "●", prompt: "Look straight at the camera" },
  ...["0", "1", "2", "3", "4", "5", "6", "7", "8"].map((d) => ({
    k: d,
    label: d,
    prompt: `Look at ${DIGIT_WORDS[+d]}`,
  })),
];

let calibAborted = false;

async function runCalibrate() {
  const dialog = $("calibDialog");
  mode = "calib";
  calibAborted = false;
  $("calibIntro").hidden = false;
  $("calibStep").hidden = true;
  $("calibResult").hidden = true;
  $("calibStart").hidden = false;
  $("calibCancel").textContent = "Cancel";
  if (!dialog.open) dialog.showModal();

  await new Promise((resolve) => {
    $("calibStart").onclick = resolve;
    $("calibCancel").onclick = () => { calibAborted = true; resolve(); };
  });
  if (calibAborted) return endCalibrate(dialog);

  $("calibIntro").hidden = true;
  $("calibStep").hidden = false;
  $("calibStart").hidden = true;
  const progress = $("calibProgress");

  const byPos = {};
  for (let i = 0; i < CALIB_STEPS.length && !calibAborted; i++) {
    const step = CALIB_STEPS[i];
    progress.value = i;
    let ok = false;
    for (let attempt = 0; attempt < 3 && !ok && !calibAborted; attempt++) {
      $("calibBig").textContent = step.label;
      $("calibText").textContent = step.prompt + (attempt ? " — once more, hold steady" : "");
      await speech.speak(step.prompt + (attempt ? ". Once more." : ""));
      await sleep(400);
      if (calibAborted) break;
      calibCapture = { active: true, frames: [] };
      $("calibBig").classList.add("capturing");
      await sleep(1400);
      calibCapture.active = false;
      $("calibBig").classList.remove("capturing");
      if (calibCapture.frames.length >= 5) {
        // Key by observer-frame digit (identity in partner mode); "C" stays "C".
        byPos[step.k === "C" ? "C" : observerDigit(step.k)] = calibCapture.frames;
        speech.beep(990, 0.07);
        ok = true;
      } else {
        speech.buzz();
      }
    }
    if (!ok && !calibAborted) {
      $("calibResult").textContent =
        "Couldn't see the eyes well enough. Check lighting and distance, then try again.";
      $("calibResult").hidden = false;
      $("calibStep").hidden = true;
      await speech.speak("Calibration failed. Check lighting and try again.");
      return endCalibrate(dialog);
    }
  }
  calibCapture = null;
  if (calibAborted) return endCalibrate(dialog);

  progress.value = CALIB_STEPS.length;
  $("calibStep").hidden = true;
  $("calibResult").hidden = false;
  const okModel = mapper.setModel(byPos);
  if (okModel) {
    $("calibResult").textContent = "Calibrated! Remembered on this device. Run the Test to check accuracy.";
    speech.chime();
    await speech.speak("Calibration complete.");
  } else {
    $("calibResult").textContent =
      "The eye movements were too small or inconsistent to build a mapping. Calibration was not applied.";
    await speech.speak("Calibration not applied.");
  }
  updateCalibState();
  $("calibCancel").textContent = "Done";
  await new Promise((resolve) => ($("calibCancel").onclick = resolve));
  endCalibrate(dialog);
}

function endCalibrate(dialog) {
  calibCapture = null;
  $("calibCancel").textContent = "Cancel";
  dialog.close();
  mode = "track";
  resetDwell();
}

function updateCalibState() {
  $("calibState").textContent = mapper.hasModel ? "Calibrated ✓" : "";
  $("calibResetBtn").hidden = !mapper.hasModel;
}

// ---------------------------------------------------------------------------
// Accuracy test

// Wait for the next committed digit (or null on timeout).
function captureCommit(ms = 8000) {
  return new Promise((resolve) => {
    testResolver = resolve;
    setTimeout(() => {
      if (testResolver) { testResolver = null; resolve(null); }
    }, ms);
  });
}

// One measurement round: prompt each of the nine digits once (shuffled) and
// count how many were classified correctly. Returns {hits, total}.
async function testRound() {
  const targets = [..."012345678"].sort(() => Math.random() - 0.5);
  let hits = 0, done = 0;
  for (const t of targets) {
    if (mode !== "test") break;
    output.textContent = `Look toward ${t}  (${done}/${targets.length})`;
    await speech.speak(DIGIT_WORDS[+t]);
    const got = await captureCommit();
    done++;
    // Prompt is ground truth. Feed the implicit calibrator only when there's
    // no explicit model (with a model the mapping stays frozen during use).
    if (!mapper.hasModel && got !== null && lastCommitVec) {
      mapper.addSample(observerDigit(t), lastCommitVec.rx, lastCommitVec.ry);
    }
    lastCommitVec = null;
    if (got === t) { hits++; speech.beep(990, 0.1); } else speech.buzz();
    await sleep(500);
  }
  return { hits, total: targets.length };
}

// per-glance %, and the implied whole-code % (four independent glances → p^4),
// which is the number that actually matters for entering a 4-digit word solo.
const perGlancePct = (r) => Math.round((r.hits / r.total) * 100);
const wholeCodePct = (r) => Math.round(Math.pow(r.hits / r.total, 4) * 100);
const roundLine = (r) => `${r.hits}/${r.total} glances (${perGlancePct(r)}%), whole code ≈ ${wholeCodePct(r)}%`;

async function runTest() {
  mode = "test";
  resetDwell();
  output.textContent = "Test starting…";
  await speech.speak("Accuracy test. Look toward each number I say, then back to center.");
  const before = await testRound();
  if (mode !== "test") { mode = "track"; resetDwell(); return; }

  // Post-reposition: the real question for a solo wheelchair user is whether
  // accuracy survives being re-seated with only an automatic recenter — no
  // recalibration. Have them move, then re-anchor the center and measure again.
  output.textContent = `Before: ${roundLine(before)} · Now reposition…`;
  await speech.speak(
    "Now change position. Lean back and sit again, or have someone move you and put you back. Then look at the camera and hold still.",
  );
  await sleep(6000);
  if (mode !== "test") { mode = "track"; resetDwell(); return; }
  recenter(true); // re-anchor the frozen center to the new resting pose
  const settleStart = performance.now();
  while (!mapper.stable && performance.now() - settleStart < 9000 && mode === "test") await sleep(150);
  await sleep(400);

  output.textContent = `Before: ${roundLine(before)} · After reposition, testing…`;
  await speech.speak("Testing again.");
  const after = await testRound();

  output.textContent = `Before reposition: ${roundLine(before)}  |  After reposition + recenter: ${roundLine(after)}`;
  await speech.speak(
    `Before repositioning, ${perGlancePct(before)} percent per glance. After, ${perGlancePct(after)} percent.`,
  );
  mode = "track";
  resetDwell();
}

// ---------------------------------------------------------------------------
// Settings dialog

function initSettingsUI() {
  const dwell = $("dwellRange");
  dwell.value = settings.dwellMs;
  $("dwellLabel").textContent = `${settings.dwellMs} ms`;
  dwell.addEventListener("input", () => {
    settings.dwellMs = +dwell.value;
    $("dwellLabel").textContent = `${settings.dwellMs} ms`;
    saveSettings();
  });

  const reach = $("reachRange");
  const reachText = () =>
    settings.reach <= 0.5 ? "small" : settings.reach <= 0.65 ? "medium" : "large";
  reach.value = settings.reach;
  $("reachLabel").textContent = reachText();
  reach.addEventListener("input", () => {
    settings.reach = +reach.value;
    $("reachLabel").textContent = reachText();
    saveSettings();
  });

  const speakDigits = $("speakDigitsCheck");
  speakDigits.checked = settings.speakDigits;
  speakDigits.addEventListener("change", () => {
    settings.speakDigits = speakDigits.checked;
    saveSettings();
  });

  const mirror = $("mirrorCheck");
  mirror.checked = settings.mirror;
  mirror.addEventListener("change", () => {
    settings.mirror = mirror.checked;
    saveSettings();
    applyMirror();
  });

  const headComp = $("headCompCheck");
  headComp.checked = settings.headComp;
  headComp.addEventListener("change", () => {
    settings.headComp = headComp.checked;
    mapper.headComp = headComp.checked;
    saveSettings();
  });

  const diag = $("diagCheck");
  diag.checked = settings.diag;
  diag.addEventListener("change", () => {
    settings.diag = diag.checked;
    saveSettings();
  });

  $("cameraSelect").addEventListener("change", async (e) => {
    settings.deviceId = e.target.value;
    saveSettings();
    stopCamera();
    try {
      await startCamera();
    } catch (err) {
      setStatus("Camera failed: " + err.message, "warn");
    }
  });

  const rate = $("rateRange");
  rate.value = settings.rate;
  speech.setRate(settings.rate);
  rate.addEventListener("input", () => {
    settings.rate = +rate.value;
    speech.setRate(settings.rate);
    saveSettings();
  });

  const voiceSel = $("voiceSelect");
  function fillVoices() {
    const voices = speech.getVoices();
    if (!voices.length) return;
    voiceSel.innerHTML = "<option value=''>Default</option>";
    for (const v of voices) {
      const opt = document.createElement("option");
      opt.value = v.voiceURI;
      opt.textContent = `${v.name} (${v.lang})`;
      voiceSel.appendChild(opt);
    }
    if (settings.voiceURI) voiceSel.value = settings.voiceURI;
  }
  fillVoices();
  speechSynthesis.addEventListener?.("voiceschanged", fillVoices);
  speech.setVoice(settings.voiceURI);
  voiceSel.addEventListener("change", () => {
    settings.voiceURI = voiceSel.value || null;
    speech.setVoice(settings.voiceURI);
    saveSettings();
  });

  $("calibBtn").addEventListener("click", () => {
    $("settingsDialog").close();
    runCalibrate();
  });
  $("calibResetBtn").addEventListener("click", () => {
    mapper.removeModel();
    updateCalibState();
  });
  updateCalibState();

  $("tuneBtn").addEventListener("click", () => {
    $("settingsDialog").close();
    runTune();
  });
  $("tuneResetBtn").addEventListener("click", () => {
    mapper.resetTune();
    updateTuneState();
  });
  updateTuneState();

  $("settingsBtn").addEventListener("click", () => $("settingsDialog").showModal());
  $("settingsClose").addEventListener("click", () => $("settingsDialog").close());
}

// ---------------------------------------------------------------------------
// Manual fallback input

$("numBox").addEventListener("input", (e) => {
  const number = e.target.value;
  const word = words[number];
  if (word) {
    lastWord = word;
    output.textContent = word;
    addHistory(number, word);
    speech.speak(word);
    e.target.value = "";
  } else if (number.length === 4) {
    output.textContent = "I couldn't find that word.";
  } else if (number.length > 4) {
    e.target.value = number.slice(4);
  }
});

// ---------------------------------------------------------------------------
// Main controls

$("speakBtn").addEventListener("click", () => {
  if (lastWord) speech.speak(lastWord);
});
$("backspaceBtn").addEventListener("click", backspace);
$("clearBtn").addEventListener("click", () => {
  code.length = 0;
  pendingSamples = [];
  renderSlots();
});
$("recenterBtn").addEventListener("click", () => recenter(false));
$("testBtn").addEventListener("click", () => runTest());

// Re-find the resting gaze. Used when the person shifts or the phone is moved:
// it reopens the (now frozen) center lock so a fresh, correct center is learned
// from where their eyes actually rest. Because a calibrated model stores each
// digit as an offset from the center, re-anchoring the center is all that's
// needed after a wheelchair transfer — the learned shape moves with them, no
// recalibration. `auto` is the hands-free path (a beep, no speech) fired when
// the face returns after an absence.
function recenter(auto = false) {
  mapper.resetCenterLock();
  resetDwell();
  setStatus("Finding their center…", "active");
  if (auto) speech.beep(440, 0.05, 0.08);
  else speech.speak("Recentering. Look toward the camera.");
}

// ---------------------------------------------------------------------------
// Startup

initSettingsUI();
$("facingSelect").value = settings.facing;

$("startBtn").addEventListener("click", async () => {
  const btn = $("startBtn");
  btn.disabled = true;
  speech.initAudio();
  try {
    setStatus("Starting camera…");
    settings.facing = $("facingSelect").value;
    settings.deviceId = null; // facing choice wins over a stale device pick
    saveSettings();
    await startCamera();
    setStatus("Loading gaze model…");
    if (!landmarker) landmarker = await createLandmarker();
    $("startScreen").hidden = true;
    $("appScreen").hidden = false;
    running = true;
    resetDwell();
    renderSlots();
    requestWakeLock();
    scheduleNext();
    updateStatus();
  } catch (err) {
    console.error(err);
    setStatus("Could not start: " + err.message, "warn");
    btn.disabled = false;
  }
});

setStatus("Ready");
