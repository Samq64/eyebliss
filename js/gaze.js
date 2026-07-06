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

// Digit meanings flipped left-right, for self mode: the eyes.svg layout is
// the observer's view of the eyes, so a person watching themselves needs the
// mirror image of it (4 = "my right", not "my left").
export const MIRROR_MAP = { 0: "3", 1: "2", 2: "1", 3: "0", 4: "5", 5: "4", 6: "8", 7: "7", 8: "6", C: "C", "?": "?" };

const TUNE_KEY = "eyebliss.tune.v2";
const GAINS_KEY = "eyebliss.gains.v1";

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
  }

  resetCenterLock() {
    this.hist = [];
    this.lockUpdates = 0;
    this.stable = NOLOCK;
  }

  _centerLock(frame, now) {
    if (NOLOCK) return;
    if (now - this.lastHistT >= 150) {
      this.lastHistT = now;
      this.hist.push({ t: now, gx: frame.gx, gy: frame.gy });
      while (this.hist.length && this.hist[0].t < now - 15000) this.hist.shift();
    }
    if (now - this.lastLockT >= 1000 && this.hist.length >= 10) {
      this.lastLockT = now;
      const med = (k) => {
        const a = this.hist.map((h) => h[k]).sort((x, y) => x - y);
        return a[a.length >> 1];
      };
      const step = (v) => clamp(v * 0.3, -0.2, 0.2);
      const sx = step(med("gx") - this.c.x);
      const sy = step(med("gy") - this.c.y);
      this.c.x = clamp(this.c.x + sx, -1.2, 1.2);
      this.c.y = clamp(this.c.y + sy, -1.2, 1.2);
      const mag = Math.hypot(sx, sy);
      if (mag > 0.15) {
        // Center moved a lot (camera bump, new person): pause digit entry
        // until the estimate settles again, and drop the older half of the
        // history so the new resting gaze takes over quickly.
        this.stable = false;
        this.lockUpdates = 0;
        this.hist = this.hist.slice(-Math.ceil(this.hist.length / 2));
      } else if (mag < 0.08) {
        this.lockUpdates++;
        if (this.lockUpdates >= 2) this.stable = true;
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
  }

  resetTune() {
    localStorage.removeItem(TUNE_KEY);
    localStorage.removeItem(GAINS_KEY);
    this.p = { ...DEFAULT_PARAMS };
    this.c = { x: 0, y: 0 };
    this.g = { ...GAIN_INIT };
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

  // Normalized gaze vector: x,y in units of "reach", y > 0 = down.
  // Also adapts the auto-gains (attack instantly, decay slowly).
  vector(frame, now = performance.now()) {
    const x0 = (frame.gx - this.c.x) / this.p.sx;
    const y0raw = frame.gy - this.c.y;
    const y0 = y0raw / (y0raw < 0 ? this.p.syUp : this.p.syDn);

    const dt = this.lastT === null ? 0 : Math.min(now - this.lastT, 1000);
    this.lastT = now;
    const decay = Math.exp(-dt / GAIN_TAU_MS);
    this.g.x = clamp(Math.max(Math.abs(x0), this.g.x * decay), GAIN_MIN.x, GAIN_MAX.x);
    if (y0 < 0) {
      this.g.up = clamp(Math.max(-y0, this.g.up * decay), GAIN_MIN.up, GAIN_MAX.up);
    } else {
      this.g.dn = clamp(Math.max(y0, this.g.dn * decay), GAIN_MIN.dn, GAIN_MAX.dn);
    }

    const x = x0 / this.g.x;
    const y = y0 / (y0 < 0 ? this.g.up : this.g.dn);
    return { x, y, m: Math.hypot(x, y) };
  }

  // reach = how far (0..1 of the person's own deflection) the gaze must
  // travel to count as a digit. Below reach*0.62 counts as center/rest.
  classify(frame, reach = 0.6, now = performance.now()) {
    if (frame.blink > BLINK_GATE) {
      return this._result("?", 0, 0, 0, true);
    }
    this._centerLock(frame, now);
    const { x, y, m } = this.vector(frame, now);
    if (m < reach * 0.62) {
      // Near rest: let the center baseline also drift smoothly toward the
      // current gaze for fine correction between median-lock updates.
      this.c.x += 0.01 * (frame.gx - this.c.x);
      this.c.y += 0.01 * (frame.gy - this.c.y);
      this.c.x = clamp(this.c.x, -1.2, 1.2);
      this.c.y = clamp(this.c.y, -1.2, 1.2);
      return this._result("C", x, y, m);
    }
    if (m < reach) return this._result("?", x, y, m);
    let deg = (Math.atan2(-y, x) * 180) / Math.PI; // 90° = up
    if (deg < -30) deg += 360; // into [-30, 330)
    for (const s of SECTORS) {
      if (deg >= s.a && deg < s.b) {
        if (deg < s.a + BOUNDARY_GUARD || deg > s.b - BOUNDARY_GUARD) {
          return this._result("?", x, y, m);
        }
        return this._result(s.d, x, y, m);
      }
    }
    return this._result("?", x, y, m);
  }

  _result(cls, x, y, m, gated = false) {
    return { cls, x, y, m, gated, gains: this.g, center: this.c, stable: this.stable };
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
