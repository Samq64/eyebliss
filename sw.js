const CACHE = "eyebliss-v5";

const ASSETS = [
  "./",
  "./index.html",
  "./style.css",
  "./manifest.json",
  "./images/eyes.svg",
  "./images/icon.svg",
  "./js/app.js",
  "./js/gaze.js",
  "./js/speech.js",
  "./js/words.js",
  "./vendor/tasks-vision/tasks-vision.js",
  "./vendor/tasks-vision/wasm/vision_wasm_internal.js",
  "./vendor/tasks-vision/wasm/vision_wasm_internal.wasm",
  "./vendor/tasks-vision/wasm/vision_wasm_nosimd_internal.js",
  "./vendor/tasks-vision/wasm/vision_wasm_nosimd_internal.wasm",
  "./models/face_landmarker.task",
];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(ASSETS)));
  self.skipWaiting();
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET") return;
  e.respondWith(
    caches.match(e.request, { ignoreSearch: true }).then(
      (cached) =>
        cached ||
        fetch(e.request).then((res) => {
          const copy = res.clone();
          if (res.ok && new URL(e.request.url).origin === location.origin) {
            caches.open(CACHE).then((c) => c.put(e.request, copy));
          }
          return res;
        }),
    ),
  );
});
