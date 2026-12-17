// (prompt 288) the ArUco detector in a Web Worker: one per eye, so the two eyes of a stereo frame are detected in
// parallel and a slow detection (a full-image scan, a CPU spike) does not block the page's main thread.
//
//   main -> worker  {type: 'init', url}                         load OpenCV.js (the same copy the page uses)
//                   {type: 'config', dict, cellMargin, subpix}  (re)build the detector (play.js makeDetector)
//                   {type: 'detect', id, bitmap, w, h, allow, light}
//                         bitmap: the eye's crop, already scaled to w x h (createImageBitmap, transferred)
//                         allow: tag ids to consider for `light` (null = all); light: measure the largest tag's levels
//   worker -> main  {type: 'ready'} | {type: 'error', error}
//                   {type: 'det', id, markers: [{id, q: [x0, y0, ... x3, y3]}], light: {p5, p95} | null, ms} | {.., error}
let cv = null, det = null, cfg = null, canvas = null, ctx = null;

function build() {
  if (!cv || !cfg) return;
  if (det) { det.delete(); det = null; }
  const dict = cv.getPredefinedDictionary(cv[cfg.dict]);
  const p = new cv.aruco_DetectorParameters();
  if (cfg.subpix && cv.CORNER_REFINE_SUBPIX !== undefined) p.cornerRefinementMethod = cv.CORNER_REFINE_SUBPIX;
  p.perspectiveRemoveIgnoredMarginPerCell = cfg.cellMargin;
  det = new cv.aruco_ArucoDetector(dict, p, new cv.aruco_RefineParameters(10, 3, true));
}

function levels(gray, q) {                              // the tag's darkest / brightest 5 % (as play.js tagLight)
  const xs = [q[0], q[2], q[4], q[6]], ys = [q[1], q[3], q[5], q[7]];
  const x0 = Math.max(0, Math.floor(Math.min(...xs))), x1 = Math.min(gray.cols - 1, Math.ceil(Math.max(...xs)));
  const y0 = Math.max(0, Math.floor(Math.min(...ys))), y1 = Math.min(gray.rows - 1, Math.ceil(Math.max(...ys)));
  const hist = new Uint32Array(256), d = gray.data, W = gray.cols, step = Math.max(1, Math.floor((x1 - x0) / 60));
  let n = 0;
  for (let y = y0; y <= y1; y += step) for (let x = x0; x <= x1; x += step) { hist[d[y * W + x]]++; n++; }
  if (n < 20) return null;
  const pct = (f) => { let c = 0; for (let i = 0; i < 256; i++) { c += hist[i]; if (c >= f * n) return i; } return 255; };
  return { p5: pct(0.05), p95: pct(0.95) };
}

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'init') {
    try {
      importScripts(m.url);
      let c = self.cv;
      if (!c.Mat) {                                      // the module is a thenable: never resolve a promise WITH it
        // in a worker its `then` never fires (OpenCV.js 4.10), onRuntimeInitialized does (~1.2 s): take whichever comes
        // (and never return the module from a .then either: it is adopted as a thenable and hangs - unwrap after await)
        const box = await new Promise((res) => {
          let done = false; const fin = (m) => { if (!done && m && m.Mat) { done = true; res({ cv: m }); } };
          c.onRuntimeInitialized = () => fin(c);
          if (typeof c.then === 'function') c.then((mod) => fin(mod));
          const poll = setInterval(() => { if (c.Mat) { clearInterval(poll); fin(c); } }, 100);
        });
        c = box.cv;
      }
      cv = c; build();
      self.postMessage({ type: 'ready' });
    } catch (err) { self.postMessage({ type: 'error', error: String(err) }); }
  } else if (m.type === 'config') {
    cfg = m; build();
  } else if (m.type === 'detect') {
    const t0 = performance.now();
    let src = null, gray = null, corners = null, ids = null, rej = null;
    try {
      if (!det) throw new Error('detector not configured');
      let imgData;
      if (m.pixels) imgData = new ImageData(new Uint8ClampedArray(m.pixels), m.w, m.h);   // RGBA copied by the page
      else {
        if (!canvas || canvas.width !== m.w || canvas.height !== m.h) { canvas = new OffscreenCanvas(m.w, m.h); ctx = canvas.getContext('2d', { willReadFrequently: true }); }
        ctx.drawImage(m.bitmap, 0, 0); m.bitmap.close();
        imgData = ctx.getImageData(0, 0, m.w, m.h);
      }
      const t1 = performance.now();
      src = cv.matFromImageData(imgData); gray = new cv.Mat();
      cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
      m.tRead = t1 - t0;
      corners = new cv.MatVector(); ids = new cv.Mat(); rej = new cv.MatVector();
      det.detectMarkers(gray, corners, ids, rej);
      const markers = [];
      for (let i = 0; i < ids.rows; i++) {
        const c = corners.get(i); markers.push({ id: ids.data32S[i], q: Array.from(c.data32F.slice(0, 8)) }); c.delete();
      }
      let light = null;
      if (m.light) {
        const side = (q) => Math.hypot(q[2] - q[0], q[3] - q[1]);
        const cand = markers.filter((mk) => !m.allow || m.allow.includes(mk.id));
        if (cand.length) light = levels(gray, cand.reduce((a, b) => (side(a.q) > side(b.q) ? a : b)).q);
      }
      self.postMessage({ type: 'det', id: m.id, markers, light, ms: performance.now() - t0, msRead: m.tRead });
    } catch (err) {
      try { m.bitmap && m.bitmap.close(); } catch (e2) { /* closed */ }
      self.postMessage({ type: 'det', id: m.id, error: String(err), ms: performance.now() - t0 });
    } finally {
      [src, gray, corners, ids, rej].forEach((x) => { if (x) x.delete(); });
    }
  }
};
