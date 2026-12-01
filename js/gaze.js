// Gaze estimation and calibrated direction mapping. A one-time per-person
// calibration (look at each board position once) learns where each digit's
// gaze lands; classification is nearest-prototype on the head-corrected gaze.
// Everything runs on-device; nothing ever leaves the browser.

import { FaceLandmarker, FilesetResolver } from "../vendor/tasks-vision/tasks-vision.js";

// Digits "0".."8" match images/eyes.svg as seen by the camera (observer view):
//   3 2 1 0   (up)
//   5     4   (sideways)
//   8 7 6     (down)
// "C" is the rest/center state, "?" means ambiguous — refuse to guess.

const WASM_BASE = "vendor/tasks-vision/wasm";
const MODEL_PATH = "models/face_landmarker.task";

export async function createLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks(WASM_BASE);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_PATH, delegate },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true, // head pose, for motion compensation
  });
  try {
    return await FaceLandmarker.createFromOptions(fileset, options("GPU"));
  } catch (e) {
    console.warn("GPU delegate failed, falling back to CPU", e);
    return await FaceLandmarker.createFromOptions(fileset, options("CPU"));
  }
}

// MediaPipe FaceMesh indices (with iris refinement).
// EYE_A appears on the image's left side, EYE_B on the right.
const EYE_A = { c1: 33, c2: 133, top: 159, bot: 145, iris: 468 };
const EYE_B = { c1: 263, c2: 362, top: 386, bot: 374, iris: 473 };

// Iris offset from the eye-corner midpoint, projected onto the eye axis (h)
// and its perpendicular (v), normalized by eye width. Roll-invariant and
// head-relative, so camera position barely matters.
function eyeFeatures(lm, e, w, h) {
  const px = (p) => p.x * w;
  const py = (p) => p.y * h;
  const c1 = lm[e.c1], c2 = lm[e.c2], iris = lm[e.iris];
  const ax = px(c2) - px(c1);
  const ay = py(c2) - py(c1);
  const width = Math.hypot(ax, ay) || 1e-6;
  const ux = ax / width, uy = ay / width;
  const nx = -uy, ny = ux;
  const mx = (px(c1) + px(c2)) / 2;
  const my = (py(c1) + py(c2)) / 2;
  const ox = px(iris) - mx;
  const oy = py(iris) - my;
  return {
    h: (ox * ux + oy * uy) / width,
    v: (ox * nx + oy * ny) / width,
    open: Math.hypot(px(lm[e.top]) - px(lm[e.bot]), py(lm[e.top]) - py(lm[e.bot])) / width,
    width,
  };
}

function blendshapeMap(result) {
  const map = {};
  const shapes = result.faceBlendshapes?.[0]?.categories;
  if (shapes) for (const c of shapes) map[c.categoryName] = c.score;
  return map;
}

// Returns null when no face is detected.
export function extractFrame(result, videoWidth, videoHeight) {
  const lm = result.faceLandmarks?.[0];
  if (!lm) return null;
  const a = eyeFeatures(lm, EYE_A, videoWidth, videoHeight);
  const b = eyeFeatures(lm, EYE_B, videoWidth, videoHeight);
  const bs = blendshapeMap(result);

  // Head pose from the facial transformation matrix (4x4, column-major). Its
  // third column is the face-forward axis expressed in camera space; how far
  // that axis tilts off the camera axis is a roll-free measure of head yaw and
  // pitch. Camera space is +x right, +y up — so headYaw > 0 when the nose
  // points image-right, headPitch > 0 when the face tilts up. (headPitch is
  // thus opposite in sign to gy, which is +down.) Used to subtract head motion
  // from the gaze estimate; signs are worth confirming on the diagnostics
  // overlay, matching how the gx/gy conventions were verified.
  let headYaw = 0, headPitch = 0;
  const tm = result.facialTransformationMatrixes?.[0]?.data;
  if (tm) {
    const fx = tm[8], fy = tm[9], fz = tm[10];
    const n = Math.hypot(fx, fy, fz) || 1;
    headYaw = fx / n;
    headPitch = fy / n;
  }
  // Blendshape "Left"/"Right" follow the image-left/right convention here;
  // verified to agree in sign with the iris-based estimate.
  const bx =
    (bs.eyeLookInLeft ?? 0) + (bs.eyeLookOutRight ?? 0) -
    (bs.eyeLookOutLeft ?? 0) - (bs.eyeLookInRight ?? 0);
  const by =
    (bs.eyeLookUpLeft ?? 0) + (bs.eyeLookUpRight ?? 0) -
    (bs.eyeLookDownLeft ?? 0) - (bs.eyeLookDownRight ?? 0);
  const blink = ((bs.eyeBlinkLeft ?? 0) + (bs.eyeBlinkRight ?? 0)) / 2;

  const ax = ((lm[EYE_A.c1].x + lm[EYE_A.c2].x) / 2) * videoWidth;
  const ay = ((lm[EYE_A.c1].y + lm[EYE_A.c2].y) / 2) * videoHeight;
  const bx2 = ((lm[EYE_B.c1].x + lm[EYE_B.c2].x) / 2) * videoWidth;
  const by2 = ((lm[EYE_B.c1].y + lm[EYE_B.c2].y) / 2) * videoHeight;

  return {
    // Raw gaze estimate, blending iris geometry with MediaPipe's gaze
    // blendshapes. gx > 0 = image-right, gy > 0 = image-down.
    // Horizontally the direct iris measurement dominates: appearance-based
    // blendshapes read weaker on low-contrast (dark) irises, and diluting a
    // good geometric signal with them costs horizontal range.
    gx: 0.65 * (((a.h - b.h) / 2) / 0.15) + 0.35 * (bx / 1.2),
    gy: 0.5 * (((a.v - b.v) / 2) / 0.1) + 0.5 * (-by / 1.0),
    blink,
    headYaw,
    headPitch,
    openA: a.open,
    openB: b.open,
    // Eye-width asymmetry grows as the head turns away from the camera.
    turn: Math.abs(Math.log(a.width / b.width)),
    eyesMid: { x: (ax + bx2) / 2, y: (ay + by2) / 2 },
    eyeSpan: Math.hypot(bx2 - ax, by2 - ay),
  };
}

// Sector-center angle per digit (degrees, 90° = up), matching eyes.svg. Used
// to place the digit labels on the on-screen overlay. Keyed by observer-frame
// digit; self mode converts through MIRROR_MAP before looking a digit up here.
export const DIGIT_ANGLE = { 4: 0, 0: 45, 1: 75, 2: 105, 3: 135, 5: 180, 8: 230, 7: 270, 6: 310 };

// Digit meanings flipped left-right, for self mode: the eyes.svg layout is
// the observer's view of the eyes, so a person watching themselves needs the
// mirror image of it (4 = "my right", not "my left").
export const MIRROR_MAP = { 0: "3", 1: "2", 2: "1", 3: "0", 4: "5", 5: "4", 6: "8", 7: "7", 8: "6", C: "C", "?": "?" };

// v2 adds the per-axis noise estimate, which can only be measured while the
// calibration frames are in hand — so a v1 model can't be migrated forward.
const MODEL_KEY = "eyebliss.model.v2";
localStorage.removeItem("eyebliss.model.v1");

// The nine board digits, observer-frame (the frame the classifier works in).
const DIGITS = ["0", "1", "2", "3", "4", "5", "6", "7", "8"];
const ZERO_VEC = { x: 0, y: 0, m: 0 };

// Head-motion compensation. The iris-in-corner gaze estimate is head-relative
// but not head-pose-invariant: when the head turns or tilts while the eyes
// hold still, the apparent iris offset shifts and reads as a false glance.
// Subtracting a scaled head-pose *deviation from rest* removes that. Only the
// deviation is used (a slow baseline follows the person's resting posture), so
// it is inert at rest and only acts while the head is actually moving — which
// also makes the sign easy to verify: turn the head with the eyes centered and
// the gaze dot should stay put, not swing. Signs are chosen for the
// counter-rotation case (eyes hold fixation as the head turns); if the
// diagnostics overlay shows the correction pushing the wrong way, flip the
// offending coefficient. Kept modest so a wrong guess can't badly overcorrect.
const HEAD_K = { x: 0.5, y: -0.5 }; // gxc = gx + K.x·Δyaw,  gyc = gy + K.y·Δpitch
const HEAD_TAU_MS = 3000; // resting head-pose baseline time constant

// Light temporal smoothing of the classified gaze. Per-frame iris-landmark
// jitter is ~a pixel; where prototype cells are small and close (the top row
// packs four digits into 90°, and its corners are diagonal), that jitter flips
// the nearest-prototype decision between neighbours. Averaging over a few
// frames settles the point inside one cell. Kept short so it costs little
// latency against the 700 ms dwell, and it snaps rather than smooths after a
// long gap or a recenter.
const SMOOTH_TAU_MS = 120;

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// Debug switch (?nolock): disables the median center lock so automated tests
// can drive the pipeline with a static image without it being absorbed as
// the resting gaze.
const NOLOCK = new URLSearchParams(location.search).has("nolock");

// Classification thresholds, in units of the person's own measurement noise
// (see measureNoise). Because the unit is a standard deviation rather than a
// fraction of eye travel, these mean the same thing for a person with a wide
// gaze range and one with a cramped one.
const MARGIN_SIGMA = 1.0; // top two digits closer than this apart → refuse
const OUTLIER_SIGMA = 5.0; // nothing within this of the gaze → refuse
const MIN_SIGMA = 0.01; // floor, so a perfectly still capture can't divide by ~0

// Per-axis measurement noise, from how much the gaze wandered *within* each
// held calibration pose. Distances are then measured in standard deviations
// per axis rather than raw gaze units, which is what makes the thresholds
// above comparable across the two axes.
//
// This matters because the vertical axis is the noisier one: extractFrame
// divides the vertical iris offset by 0.1 and the horizontal by 0.15, so the
// same landmark jitter lands ~1.5x larger vertically, on top of the vertical
// eye range being the smaller of the two to begin with. Weighting both axes
// equally lets that extra vertical jitter carry as much weight as a real
// horizontal movement.
//
// Spread is measured as a median absolute deviation (scaled to a Gaussian
// sigma) and pooled across poses, so one pose where the person glanced away
// mid-capture doesn't set the noise level for the whole model.
function measureNoise(byPos) {
  const med = (a) => a.sort((m, n) => m - n)[a.length >> 1];
  const devs = { gx: [], gy: [] };
  for (const frames of Object.values(byPos)) {
    for (const k of ["gx", "gy"]) {
      const c = med(frames.map((f) => f[k]));
      for (const f of frames) devs[k].push(Math.abs(f[k] - c));
    }
  }
  const sigma = (a) => Math.max(1.4826 * (a.length ? med(a) : 0), MIN_SIGMA);
  return { x: sigma(devs.gx), y: sigma(devs.gy) };
}

export class GazeMapper {
  constructor() {
    this.c = { x: 0, y: 0 }; // live resting-gaze center, in head-corrected gaze space
    // Per-person prototype model from the one-time calibration. Each digit is a
    // learned gaze point stored as an offset from the calibration center, so
    // re-anchoring the live center (a recenter after the person is repositioned)
    // shifts the whole template with them without a recalibrate.
    this.model = null;
    try {
      const s = JSON.parse(localStorage.getItem(MODEL_KEY) || "null");
      if (s && s.protos && s.scale && s.center && s.noise) this._useModel(s);
    } catch {
      /* ignore corrupt model */
    }
    // Slow-tracking resting head pose; compensation subtracts deviations from it.
    this.head = { yaw: 0, pitch: 0, init: false };
    this.headComp = true;
    // Smoothed gaze for the classifier (see SMOOTH_TAU_MS).
    this.sg = { x: 0, y: 0 };
    this.smoothInit = false;
    this.lastT = null;
    // Median-based center lock. The resting gaze can be strongly biased
    // relative to the camera (e.g. a laptop webcam above the screen reads
    // "looking at the screen" as a constant up-gaze), so the center is
    // estimated as the running median of where the gaze actually spends its
    // time — that converges regardless of how large the bias is.
    this.hist = [];
    this.lastHistT = 0;
    this.lastLockT = 0;
    this.lockUpdates = 0;
    this.stable = NOLOCK;
    // A calibrated model ships its own center; treat it as already locked so
    // classification is live immediately (a recenter reopens the lock later).
    if (this.model) {
      this.c = { ...this.model.center };
      this.stable = true;
    }
  }

  get hasModel() {
    return !!this.model;
  }

  // Build the per-person model from calibration captures: byPos maps each of
  // "C" and observer-frame "0".."8" to an array of {gx,gy} head-corrected gaze
  // samples. Returns false if any pose is missing or the eye movement was too
  // small to be usable. Establishes the center and marks the mapper locked.
  setModel(byPos) {
    const med = (arr, k) => {
      const s = arr.map((f) => f[k]).sort((a, b) => a - b);
      return s[s.length >> 1];
    };
    const need = ["C", ...DIGITS];
    for (const k of need) if (!byPos[k] || byPos[k].length < 5) return false;
    const cx = med(byPos.C, "gx");
    const cy = med(byPos.C, "gy");
    const protos = {};
    for (const d of DIGITS) {
      protos[d] = { x: med(byPos[d], "gx") - cx, y: med(byPos[d], "gy") - cy };
    }
    const mags = DIGITS.map((d) => Math.hypot(protos[d].x, protos[d].y)).sort((a, b) => a - b);
    const scale = mags[mags.length >> 1] || 0;
    if (scale < 0.05) return false; // barely moved — unusable calibration
    this._useModel({ protos, scale, center: { x: cx, y: cy }, noise: measureNoise(byPos) });
    this.c = { x: cx, y: cy };
    this.stable = true;
    localStorage.setItem(MODEL_KEY, JSON.stringify(this.model));
    return true;
  }

  // Adopt a model and pre-divide its prototypes by the per-axis noise, so the
  // per-frame hot loop compares points that are already in sigma units.
  _useModel(model) {
    this.wp = {};
    for (const d of DIGITS) {
      const p = model.protos[d];
      if (p) this.wp[d] = { x: p.x / model.noise.x, y: p.y / model.noise.y };
    }
    this.model = model;
  }

  removeModel() {
    this.model = null;
    this.wp = null;
    localStorage.removeItem(MODEL_KEY);
    this.resetCenterLock();
  }

  resetCenterLock() {
    this.hist = [];
    this.lockUpdates = 0;
    this.stable = NOLOCK;
    this.head.init = false; // new camera/posture → re-learn resting head pose
    this.smoothInit = false; // let the gaze smoother snap to the new pose
  }

  _centerLock(gx, gy, now) {
    // Once locked, hold the center still until an explicit recenter. Chasing
    // the running median forever let the "center" creep toward whatever digits
    // were being used — entering a code parks the gaze off-center for most of
    // the 15 s window, so the median absorbed it and biased every later
    // reading. That creep is the main reason accuracy rotted the longer a
    // session ran; freezing on lock stops it. A recenter reopens the lock.
    if (NOLOCK || this.stable) return;
    if (now - this.lastHistT >= 150) {
      this.lastHistT = now;
      this.hist.push({ t: now, gx, gy });
      while (this.hist.length && this.hist[0].t < now - 15000) this.hist.shift();
    }
    if (now - this.lastLockT >= 1000 && this.hist.length >= 10) {
      this.lastLockT = now;
      const med = (k) => {
        const a = this.hist.map((h) => h[k]).sort((x, y) => x - y);
        return a[a.length >> 1];
      };
      // Residual = how far the current center still is from where the gaze
      // actually rests. Lock/unlock decisions key off the *residual*, not the
      // step size: a step is a fixed fraction of the residual, so "small step"
      // could still mean a big remaining error — which used to let the lock
      // declare itself settled ~0.1 short of the true center, biasing every
      // reading. Step at a higher gain so it converges in a few seconds, and
      // only call it stable once the residual is genuinely small.
      const rx = med("gx") - this.c.x;
      const ry = med("gy") - this.c.y;
      const residual = Math.hypot(rx, ry);
      this.c.x = clamp(this.c.x + clamp(rx * 0.5, -0.25, 0.25), -1.2, 1.2);
      this.c.y = clamp(this.c.y + clamp(ry * 0.5, -0.25, 0.25), -1.2, 1.2);
      if (residual > 0.3) {
        // Resting gaze is far from the current estimate (new person/posture
        // mid-settle): drop the older half of the history so it re-anchors fast.
        this.stable = false;
        this.lockUpdates = 0;
        this.hist = this.hist.slice(-Math.ceil(this.hist.length / 2));
      } else if (residual < 0.05) {
        this.lockUpdates++;
        if (this.lockUpdates >= 2) this.stable = true;
      } else {
        this.lockUpdates = 0; // still converging — don't count toward stable
      }
    }
  }

  // Shared per-frame front-end: advances dt and the resting head-pose baseline,
  // and returns the head-motion-compensated gaze (gx, gy). Both the center lock
  // and the classifier work from this, so head compensation is applied once.
  _advance(frame, now) {
    const dt = this.lastT === null ? 0 : Math.min(now - this.lastT, 1000);
    this.lastT = now;
    // The baseline follows resting pose slowly, so only genuine head movement
    // produces a nonzero deviation (see HEAD_K).
    if (!this.head.init) {
      this.head.yaw = frame.headYaw;
      this.head.pitch = frame.headPitch;
      this.head.init = true;
    } else {
      const ah = 1 - Math.exp(-dt / HEAD_TAU_MS);
      this.head.yaw += ah * (frame.headYaw - this.head.yaw);
      this.head.pitch += ah * (frame.headPitch - this.head.pitch);
    }
    const gx = this.headComp ? frame.gx + HEAD_K.x * (frame.headYaw - this.head.yaw) : frame.gx;
    const gy = this.headComp ? frame.gy + HEAD_K.y * (frame.headPitch - this.head.pitch) : frame.gy;
    return { dt, gx, gy };
  }

  // Head-corrected gaze for calibration capture (updates the head baseline like
  // a live frame, but does not touch the center lock or classify).
  correctedGaze(frame, now = performance.now()) {
    const { gx, gy } = this._advance(frame, now);
    return { gx, gy };
  }

  // Nearest learned prototype in head-corrected gaze space, re-anchored to the
  // live center. Distances are measured in per-axis noise sigma (see
  // measureNoise), so the vertical axis — the noisier and usually the shorter
  // of the two — is weighted by how trustworthy it actually is on this person
  // rather than counting the same as the horizontal. reach tunes how "sticky"
  // rest is. The returned x/y/m stay in eye-travel units for the overlay.
  _classifyModel(gx, gy, reach) {
    const vx = gx - this.c.x;
    const vy = gy - this.c.y;
    const scale = this.model.scale || 1;
    const v = { x: vx / scale, y: vy / scale, m: Math.hypot(vx, vy) / scale };
    const nx = vx / this.model.noise.x;
    const ny = vy / this.model.noise.y;
    let best = null, bestD = Infinity, second = Infinity;
    for (const d of DIGITS) {
      const p = this.wp[d];
      const dist = Math.hypot(nx - p.x, ny - p.y);
      if (dist < bestD) { second = bestD; bestD = dist; best = d; }
      else if (dist < second) second = dist;
    }
    // Distance to rest (the calibration center is the origin here), biased by
    // the reach slider: a larger "eye travel needed" makes rest win more often,
    // so small drifts stay at center instead of registering a digit.
    const dC = Math.hypot(nx, ny) * (0.6 / reach);
    if (dC <= bestD) return this._result("C", v);
    // Refuse to guess when two digits are almost equally close, or when the
    // gaze lands far outside every learned cluster (e.g. a large head move).
    if (second - bestD < MARGIN_SIGMA) return this._result("?", v);
    if (bestD > OUTLIER_SIGMA) return this._result("?", v);
    return this._result(best, v);
  }

  // reach tunes the rest/center dead-zone (see _classifyModel). Returns "?"
  // until the device has been calibrated for this person. The caller (app.js)
  // already screens out genuine eye closure before this is called — using
  // openness, not the blink blendshape, since a downward glance at digit 7
  // naturally lowers the lids and reads as a partial blink.
  classify(frame, reach = 0.6, now = performance.now()) {
    const { dt, gx, gy } = this._advance(frame, now);
    this._centerLock(gx, gy, now);
    if (!this.model) return this._result("?", ZERO_VEC);
    // Smooth the gaze a little before classifying (raw gaze still drives the
    // center lock). Snaps on the first frame or after a long gap so it never
    // lags across a recenter.
    const a = this.smoothInit ? 1 - Math.exp(-dt / SMOOTH_TAU_MS) : 1;
    this.smoothInit = true;
    this.sg.x += a * (gx - this.sg.x);
    this.sg.y += a * (gy - this.sg.y);
    return this._classifyModel(this.sg.x, this.sg.y, reach);
  }

  _result(cls, v) {
    return {
      cls,
      x: v.x, y: v.y, m: v.m,
      center: this.c,
      head: { yaw: this.head.yaw, pitch: this.head.pitch },
      stable: this.stable,
    };
  }
}
