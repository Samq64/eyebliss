# Eyebliss

An eye-gaze version of [Bliss Board for C.A.R.E.](https://github.com/Samq64/blissboard).
Point a camera at the bliss board user and Eyebliss reads their eye direction,
enters the digits, and speaks the finished word with text to speech — no manual
typing and **no calibration**.

The digit layout matches the C.A.R.E. convention (`images/eyes.svg`, as seen by
the observer/camera):

```
3   2   1   0     (up)
5           4     (sideways)
  8   7   6       (down)
```

## Privacy

- All video processing happens **on this device** in the browser, using a
  locally bundled copy of MediaPipe Face Landmarker (WebAssembly).
- No video, images, gaze data, or words ever leave the device. There is no
  server, no analytics, and no CDN dependency at runtime.
- The app is a PWA and works fully offline after the first load.
- Settings and the optional tuning profile are stored only in `localStorage`.

## Setup

Camera access requires a secure context, so serve over `localhost` or HTTPS:

```
python -m http.server
```

or, on Windows without Python:

```
powershell -ExecutionPolicy Bypass -File serve.ps1
```

Then open <http://localhost:8000> (or <http://localhost:8123> for `serve.ps1`).
On a phone, host it (e.g. GitHub Pages) — plain `http://` on a LAN IP will not
get camera access.

## Using it

1. **Start** — rear camera if a partner holds the phone, front camera for
   self-testing. Tracking begins immediately; there is nothing to calibrate.
2. Talk: the user looks toward a digit and holds until the beep, then looks
   back to center (a soft tick confirms it's ready for the next digit). After
   four digits the word is spoken and added to the history.
3. The overlay shows what the tracker sees: a white dot follows the gaze, and
   a digit registers when the dot crosses the ring and dwells.

### Self mode

Settings → "Self mode" is for using Eyebliss on yourself (front camera). It
mirrors the preview **and the digit meanings**: the standard layout is the
observer's view of someone else's eyes, so from your own point of view it's
flipped — in self mode, 4 is your right, 5 is your left, 0 is up-right, and
the overlay matches what you see.

### Corrections

- Blink **~1 second**: delete the last digit ("Deleted").
- Blink **~3 seconds**: clear the whole code ("Cleared").
- The ⌫ / Clear buttons do the same for the partner.
- Manual code entry is still available below the controls as a fallback.

### Checking and improving accuracy

- **Test** prompts nine random digits and reports the hit rate, so you know
  whether to trust the tracking before a real conversation.
- If a specific person's eye movements read poorly, Settings → **Fine-tune**
  runs a one-time, 15-second, voice-prompted adjustment (5 gaze positions).
  It's saved on the device — once, not per use — and can be removed anytime.
- Settings → **Eye travel needed** adjusts how far the eyes must move to
  register: lower it for people with a limited range of eye motion.

## Tips

- Light the face evenly; avoid a bright window behind the user.
- Camera roughly at eye height, about arm's length away.
- The gaze mapping is relative to the head, so a fixed head position (e.g.
  wheelchair headrest) works best; the app warns if the face turns too far
  from the camera.
- The top row (3‑2‑1‑0) packs four positions into the up direction and is the
  hardest to distinguish — the Test button tells you how well it's working.
- If a direction won't register, the app is deliberately refusing to guess:
  the gaze is landing between two zones. Slightly bigger eye movements or a
  lower "eye travel" setting help.

## How it works

1. [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
   (bundled in `vendor/` and `models/`) tracks 478 face landmarks including
   the irises, plus eye blendshapes, at ~30 fps on-device.
2. `js/gaze.js` fuses two head-relative gaze estimates — iris offsets within
   the eye corners (roll-invariant geometry) and MediaPipe's gaze blendshapes
   — into one gaze vector. Because both are person-normalized, no per-user
   calibration is needed.
3. The vector maps to the nine digit zones by angle and magnitude, with a
   dead zone for rest, guard bands at zone boundaries ("refuse to guess"),
   and a resting-center baseline that continuously self-adjusts, so camera
   moves and lighting changes never require a reset.
4. A dwell state machine (hold the digit for the dwell time, re-arm on return
   to center) turns gaze into digits; blinks handle corrections; the Web
   Speech API speaks digits and words.
