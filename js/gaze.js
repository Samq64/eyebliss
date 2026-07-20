// Gaze estimation and direction mapping. No calibration required: MediaPipe's
// iris landmarks and gaze blendshapes are person- and head-relative, so a
// fixed geometric mapping with a slowly self-adjusting center works out of
// the box. Everything runs on-device; nothing ever leaves the browser.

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

// Angular sectors matching eyes.svg. 0° = image-right, 90° = up.
const SECTORS = [
  { d: "4", a: -30, b: 30 },
  { d: "0", a: 30, b: 60 },
  { d: "1", a: 60, b: 90 },
  { d: "2", a: 90, b: 120 },
  { d: "3", a: 120, b: 150 },
  { d: "5", a: 150, b: 210 },
  { d: "8", a: 210, b: 250 },
  { d: "7", a: 250, b: 290 },
  { d: "6", a: 290, b: 330 },
];
const BOUNDARY_GUARD = 5; // degrees near a sector edge that classify as "?"

// Sector-center angle per digit (degrees, 90° = up), matching SECTORS. Used
// for the on-screen overlay and as the target direction for implicit
// calibration. Keyed by observer-frame digit (the frame the classifier works
// in); self mode converts through MIRROR_MAP before looking a digit up here.
export const DIGIT_ANGLE = { 4: 0, 0: 45, 1: 75, 2: 105, 3: 135, 5: 180, 8: 230, 7: 270, 6: 310 };

// Digit meanings flipped left-right, for self mode: the eyes.svg layout is
// the observer's view of the eyes, so a person watching themselves needs the
// mirror image of it (4 = "my right", not "my left").
export const MIRROR_MAP = { 0: "3", 1: "2", 2: "1", 3: "0", 4: "5", 5: "4", 6: "8", 7: "7", 8: "6", C: "C", "?": "?" };

const TUNE_KEY = "eyebliss.tune.v2";
const GAINS_KEY = "eyebliss.gains.v1";
const CALIB_KEY = "eyebliss.calib.v1";
const MODEL_KEY = "eyebliss.model.v1";

// The nine board digits, observer-frame (the frame the classifier works in).
const DIGITS = ["0", "1", "2", "3", "4", "5", "6", "7", "8"];
const ZERO_VEC = { x: 0, y: 0, m: 0, rx: 0, ry: 0 };

// Implicit calibration: a ridge-regularized affine map (2x2 + offset) applied
// to the normalized gaze vector, learned from moments where we actually know
// where the person was looking — a completed valid word, or an accuracy-test
// prompt. No dedicated calibration step; the mapping just sharpens with use.
// The ridge prior is the identity map, so with little data it stays a no-op
// and only bends as evidence accumulates. Each target preserves its glance's
// magnitude, so this corrects direction (which sector) without disturbing the
// reach gating that separates a real glance from rest.
const CALIB_LAMBDA = 8; // strength of the identity prior, in pseudo-samples
const CALIB_MIN_N = 6; // stay at identity until this many real samples land

// Solve a 3x3 linear system by Gaussian elimination with partial pivoting.
// Returns null if singular.
function solve3(M, b) {
  const a = [
    [M[0][0], M[0][1], M[0][2], b[0]],
    [M[1][0], M[1][1], M[1][2], b[1]],
    [M[2][0], M[2][1], M[2][2], b[2]],
  ];
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
    if (Math.abs(a[piv][col]) < 1e-12) return null;
    [a[col], a[piv]] = [a[piv], a[col]];
    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const f = a[r][col] / a[col][col];
      for (let k = col; k < 4; k++) a[r][k] -= f * a[col][k];
    }
  }
  return [a[0][3] / a[0][0], a[1][3] / a[1][1], a[2][3] / a[2][2]];
}

// Accumulates labeled (observed vector -> target vector) pairs as running
// sufficient statistics (so no raw points are kept), and refits two ridge
// regressions — one per output axis — toward the identity map.
class Calibrator {
  constructor() {
    this._blank();
    try {
      const s = JSON.parse(localStorage.getItem(CALIB_KEY) || "null");
      if (s && s.A && s.bx && s.by) {
        this.A = s.A;
        this.bx = s.bx;
        this.by = s.by;
        this.n = s.n || 0;
      }
    } catch {
      /* ignore corrupt state */
    }
    this._solve();
  }

  _blank() {
    this.A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; // Σ z·zᵀ, with z = [x, y, 1]
    this.bx = [0, 0, 0]; // Σ z·targetX
    this.by = [0, 0, 0]; // Σ z·targetY
    this.n = 0;
    this.wx = [1, 0, 0]; // identity until data says otherwise
    this.wy = [0, 1, 0];
  }

  reset() {
    this._blank();
    localStorage.removeItem(CALIB_KEY);
  }

  add(x, y, tx, ty) {
    const z = [x, y, 1];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) this.A[i][j] += z[i] * z[j];
      this.bx[i] += z[i] * tx;
      this.by[i] += z[i] * ty;
    }
    this.n++;
    this._solve();
    localStorage.setItem(CALIB_KEY, JSON.stringify({ A: this.A, bx: this.bx, by: this.by, n: this.n }));
  }

  _solve() {
    const l = CALIB_LAMBDA;
    const M = [
      [this.A[0][0] + l, this.A[0][1], this.A[0][2]],
      [this.A[1][0], this.A[1][1] + l, this.A[1][2]],
      [this.A[2][0], this.A[2][1], this.A[2][2] + l],
    ];
    // (ZᵀZ + λI) w = Zᵀt + λ·w₀, with w₀ the identity row for each axis.
    this.wx = solve3(M, [this.bx[0] + l, this.bx[1], this.bx[2]]) || [1, 0, 0];
    this.wy = solve3(M, [this.by[0], this.by[1] + l, this.by[2]]) || [0, 1, 0];
  }

  apply(x, y) {
    if (this.n < CALIB_MIN_N) return { x, y };
    return {
      x: this.wx[0] * x + this.wx[1] * y + this.wx[2],
      y: this.wy[0] * x + this.wy[1] * y + this.wy[2],
    };
  }
}

const DEFAULT_PARAMS = {
  cx: 0, // resting-gaze center offset
  cy: 0,
  sx: 1.0, // base scales; per-axis auto-gain adapts on top of these
  syUp: 1.0,
  syDn: 1.0,
};

// Auto-gain: each axis's scale is a decayed running maximum of the person's
// own movements. Initialized low so small eye movements register right away;
// a big glance instantly raises the gain (attack), and it decays slowly so a
// person's range, camera, and lighting define "full deflection" — no
// calibration, no fixed constants to be wrong.
// Floors sit low so people with a small measured range (small eye movements,
// low iris contrast) still reach full deflection; the decay is quick enough
// that the gains settle onto a weak signal within ~10 s of use.
const GAIN_INIT = { x: 0.35, up: 0.3, dn: 0.35 };
const GAIN_MIN = { x: 0.2, up: 0.15, dn: 0.2 };
const GAIN_MAX = { x: 2.0, up: 1.5, dn: 2.0 };
const GAIN_TAU_MS = 15000;

// Even a partial lid closure corrupts the vertical estimate (it reads as a
// downward glance), so classification is gated well below the "closed" level.
export const BLINK_GATE = 0.35;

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

export class GazeMapper {
  constructor() {
    this.p = { ...DEFAULT_PARAMS, ...(this.loadTune() || {}) };
    // Live center baseline, self-adjusting; starts at the tuned/default center.
    this.c = { x: this.p.cx, y: this.p.cy };
    this.g = { ...GAIN_INIT, ...(this.loadGains() || {}) };
    this.calib = new Calibrator();
    // Per-person prototype model (one-time calibration). When present it fully
    // replaces the sector heuristic: each digit has a learned gaze point, so
    // there is no assumption of radial symmetry and no auto-gain guessing.
    // Stored as offsets from the calibration center in head-corrected gaze
    // space, so re-anchoring the live center (a recenter after the person is
    // repositioned) shifts the whole template with them without a recalibrate.
    this.model = null;
    try {
      const s = JSON.parse(localStorage.getItem(MODEL_KEY) || "null");
      if (s && s.protos && s.scale) this.model = s;
    } catch {
      /* ignore corrupt model */
    }
    // Slow-tracking resting head pose; compensation subtracts deviations from it.
    this.head = { yaw: 0, pitch: 0, init: false };
    this.headComp = true;
    // Smoothed gaze for the calibrated classifier (see SMOOTH_TAU_MS).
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
    this.model = { protos, scale, center: { x: cx, y: cy } };
    this.c = { x: cx, y: cy };
    this.stable = true;
    localStorage.setItem(MODEL_KEY, JSON.stringify(this.model));
    return true;
  }

  removeModel() {
    this.model = null;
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

  loadTune() {
    try {
      return JSON.parse(localStorage.getItem(TUNE_KEY) || "null");
    } catch {
      return null;
    }
  }

  saveTune(params) {
    this.p = { ...DEFAULT_PARAMS, ...params };
    this.c = { x: this.p.cx, y: this.p.cy };
    // Tuned bases carry the person's scale; gains restart neutral.
    this.g = { x: 1, up: 1, dn: 1 };
    localStorage.setItem(TUNE_KEY, JSON.stringify(params));
    this.saveGains();
    this.calib.reset(); // relearn the affine correction on top of the new base
  }

  resetTune() {
    localStorage.removeItem(TUNE_KEY);
    localStorage.removeItem(GAINS_KEY);
    this.p = { ...DEFAULT_PARAMS };
    this.c = { x: 0, y: 0 };
    this.g = { ...GAIN_INIT };
    this.calib.reset();
  }

  get tuned() {
    return !!this.loadTune();
  }

  loadGains() {
    try {
      return JSON.parse(localStorage.getItem(GAINS_KEY) || "null");
    } catch {
      return null;
    }
  }

  saveGains() {
    localStorage.setItem(GAINS_KEY, JSON.stringify(this.g));
  }

  // Shared per-frame front-end: advances dt and the resting head-pose baseline,
  // and returns the head-motion-compensated gaze (gx, gy). Everything
  // downstream — center lock, heuristic vector, prototype model — works from
  // this corrected gaze, so head compensation is applied exactly once.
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

  // Heuristic (uncalibrated) normalized vector: x,y in units of "reach",
  // y > 0 = down. Adapts the auto-gains (attack instantly, decay slowly).
  _heuristicVector(gx, gy, dt) {
    const x0 = (gx - this.c.x) / this.p.sx;
    const y0raw = gy - this.c.y;
    const y0 = y0raw / (y0raw < 0 ? this.p.syUp : this.p.syDn);
    // Auto-gain: attack instantly to fit a bigger glance, then decay slowly so
    // the range keeps tracking the person's actual deflection. (Freezing only
    // the decay, as before, turned it into a one-way ratchet — a stray large
    // frame raised the gain for good and the required eye travel kept growing.)
    const decay = Math.exp(-dt / GAIN_TAU_MS);
    this.g.x = clamp(Math.max(Math.abs(x0), this.g.x * decay), GAIN_MIN.x, GAIN_MAX.x);
    if (y0 < 0) {
      this.g.up = clamp(Math.max(-y0, this.g.up * decay), GAIN_MIN.up, GAIN_MAX.up);
    } else {
      this.g.dn = clamp(Math.max(y0, this.g.dn * decay), GAIN_MIN.dn, GAIN_MAX.dn);
    }
    const rx = x0 / this.g.x;
    const ry = y0 / (y0 < 0 ? this.g.up : this.g.dn);
    const c = this.calib.apply(rx, ry);
    return { x: c.x, y: c.y, m: Math.hypot(c.x, c.y), rx, ry };
  }

  // Calibrated classification: nearest learned prototype in head-corrected gaze
  // space, re-anchored to the live center. reach tunes how "sticky" rest is.
  _classifyModel(gx, gy, reach) {
    const vx = gx - this.c.x;
    const vy = gy - this.c.y;
    const scale = this.model.scale || 1;
    const v = { x: vx / scale, y: vy / scale, m: Math.hypot(vx, vy) / scale, rx: vx, ry: vy };
    let best = null, bestD = Infinity, second = Infinity;
    for (const d of DIGITS) {
      const p = this.model.protos[d];
      const dist = Math.hypot(vx - p.x, vy - p.y);
      if (dist < bestD) { second = bestD; bestD = dist; best = d; }
      else if (dist < second) second = dist;
    }
    // Distance to rest (the calibration center is the origin here), biased by
    // the reach slider: a larger "eye travel needed" makes rest win more often,
    // so small drifts stay at center instead of registering a digit.
    const dC = v.m * scale * (0.6 / reach);
    if (dC <= bestD) return this._result("C", v);
    // Refuse to guess when two digits are almost equally close, or when the
    // gaze lands far outside every learned cluster (e.g. a large head move).
    if ((second - bestD) / scale < 0.12) return this._result("?", v);
    if (bestD / scale > 1.6) return this._result("?", v);
    return this._result(best, v);
  }

  // Feed a labeled example: the person was looking toward observer-frame
  // `digit` when the uncorrected normalized vector was (rx, ry). The target
  // keeps the sample's own magnitude, so only its direction is corrected —
  // reach gating is left untouched.
  addSample(digit, rx, ry) {
    const ang = DIGIT_ANGLE[digit];
    if (ang === undefined) return; // "C"/"?" carry no direction
    const r = Math.hypot(rx, ry);
    if (r < 1e-3) return;
    const rad = (ang * Math.PI) / 180;
    this.calib.add(rx, ry, r * Math.cos(rad), -r * Math.sin(rad));
  }

  resetCalib() {
    this.calib.reset();
  }

  // reach = how far (0..1 of the person's own deflection) the gaze must
  // travel to count as a digit. Below reach*0.62 counts as center/rest.
  classify(frame, reach = 0.6, now = performance.now()) {
    if (frame.blink > BLINK_GATE) return this._result("?", ZERO_VEC, true);
    const { dt, gx, gy } = this._advance(frame, now);
    this._centerLock(gx, gy, now);
    if (this.model) {
      // Smooth the gaze a little before classifying (raw gaze still drives the
      // center lock). Snaps on the first frame or after a long gap so it never
      // lags across a recenter.
      const a = this.smoothInit ? 1 - Math.exp(-dt / SMOOTH_TAU_MS) : 1;
      this.smoothInit = true;
      this.sg.x += a * (gx - this.sg.x);
      this.sg.y += a * (gy - this.sg.y);
      return this._classifyModel(this.sg.x, this.sg.y, reach);
    }

    const v = this._heuristicVector(gx, gy, dt);
    const { x, y, m } = v;
    if (m < reach * 0.62) {
      // While still settling, let the center drift smoothly toward the current
      // gaze for fine correction between median-lock updates. Once locked the
      // center is frozen (see _centerLock), so this stops too — otherwise it
      // would be another slow path for the center to creep.
      if (!this.stable) {
        this.c.x = clamp(this.c.x + 0.01 * (gx - this.c.x), -1.2, 1.2);
        this.c.y = clamp(this.c.y + 0.01 * (gy - this.c.y), -1.2, 1.2);
      }
      return this._result("C", v);
    }
    if (m < reach) return this._result("?", v);
    let deg = (Math.atan2(-y, x) * 180) / Math.PI; // 90° = up
    if (deg < -30) deg += 360; // into [-30, 330)
    for (const s of SECTORS) {
      if (deg >= s.a && deg < s.b) {
        if (deg < s.a + BOUNDARY_GUARD || deg > s.b - BOUNDARY_GUARD) {
          return this._result("?", v);
        }
        return this._result(s.d, v);
      }
    }
    return this._result("?", v);
  }

  _result(cls, v, gated = false) {
    return {
      cls,
      x: v.x, y: v.y, m: v.m,
      rx: v.rx, ry: v.ry, // uncorrected vector, for implicit calibration
      gated,
      gains: this.g,
      center: this.c,
      head: { yaw: this.head.yaw, pitch: this.head.pitch },
      stable: this.stable,
    };
  }
}

// Optional quick tune: median raw gaze per pose -> personal center + reach.
// Poses: C (rest), 4 (right), 5 (left), 1 (up), 7 (down).
export function tuneFromSamples(byPose) {
  const med = (arr) => {
    const s = [...arr].sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  };
  const pose = {};
  for (const [k, frames] of Object.entries(byPose)) {
    if (frames.length < 5) return null;
    pose[k] = { gx: med(frames.map((f) => f.gx)), gy: med(frames.map((f) => f.gy)) };
  }
  const cx = pose.C.gx, cy = pose.C.gy;
  const sx = (Math.abs(pose["4"].gx - cx) + Math.abs(pose["5"].gx - cx)) / 2;
  // "1" is up-and-slightly-right (75° sector center): its vertical component
  // is sin(75°) ≈ 0.97 of full reach — close enough to use directly.
  const syUp = Math.abs(pose["1"].gy - cy);
  const syDn = Math.abs(pose["7"].gy - cy);
  if (sx < 0.15 || syUp < 0.08 || syDn < 0.08) return null; // barely moved
  return { cx, cy, sx, syUp, syDn };
}
