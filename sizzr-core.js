/* SIZZR foot scan: client-side measurement core (OpenCV.js). No network, no uploads.
   Everything here runs in the browser; photos are never sent anywhere. */
(function (global) {
  'use strict';
  const PPM = 4;            // warped working resolution, px per mm
  const PAD = 20;           // mm of table kept around the page in the warped image
  const MAX_DIM = 2400;     // longest side of the photo used for analysis (px)
  const SCALE_TOL = 0.02;   // reject print scaled by more than 2 %
  const MAX_REPROJ_MM = 1.6;

  let LAYOUTS = null;
  let cvReady = null;

  function loadCV() {
    if (cvReady) return cvReady;
    cvReady = new Promise((resolve, reject) => {
      const t0 = Date.now();
      const tick = () => {
        const c = global.cv;
        if (c && c.Mat && c.aruco_ArucoDetector) return resolve(c);
        if (c && typeof c.then === 'function' && !c.__thenned) {
          c.__thenned = true;
          // opencv.js returns a thenable module; resolve without re-resolving the thenable itself
          c.then((m) => { global.cv = m; });
        }
        if (Date.now() - t0 > 120000) return reject(new Error('OpenCV failed to load'));
        setTimeout(tick, 40);
      };
      tick();
    });
    return cvReady;
  }

  async function loadLayouts(url) {
    if (LAYOUTS) return LAYOUTS;
    const r = await fetch(url || 'template/layout.json');
    LAYOUTS = await r.json();
    return LAYOUTS;
  }

  /* ---------- sizing (standard published charts; sizes vary by brand) ---------- */
  const r05 = (v) => Math.round(v * 2) / 2;
  const fmt = (v) => (Number.isInteger(v) ? String(v) : v.toFixed(1));
  function sizesFor(lenMm) {
    const L = lenMm;
    const ukM = 8 + (L - 262) / 8.467;
    const usW = 10.5 + (L - 267) / 8.467;
    return {
      men: { AU: fmt(r05(ukM)), UK: fmt(r05(ukM)), US: fmt(r05(ukM + 1)), EU: fmt(r05(42 + (L - 262) / 6.667)) },
      women: { AU: fmt(r05(usW)), UK: fmt(r05(usW - 2)), US: fmt(r05(usW)), EU: fmt(r05(42 + (L - 267) / 6.667)) },
      mondo: Math.ceil(L / 5) * 5,
    };
  }
  function widthLabel(ratio) {
    if (ratio < 0.355) return 'NARROW';
    if (ratio > 0.395) return 'WIDE';
    return 'STANDARD';
  }

  /* ---------- helpers ---------- */
  function solveLS(A, b, n) { // normal equations, small n
    const M = Array.from({ length: n }, () => new Float64Array(n + 1));
    for (let k = 0; k < A.length; k++) {
      const a = A[k];
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) M[i][j] += a[i] * a[j];
        M[i][n] += a[i] * b[k];
      }
    }
    for (let i = 0; i < n; i++) M[i][i] += 1e-9;
    for (let i = 0; i < n; i++) {
      let p = i;
      for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r;
      [M[i], M[p]] = [M[p], M[i]];
      const d = M[i][i];
      for (let j = i; j <= n; j++) M[i][j] /= d;
      for (let r = 0; r < n; r++) if (r !== i) {
        const f = M[r][i];
        if (f) for (let j = i; j <= n; j++) M[r][j] -= f * M[i][j];
      }
    }
    return M.map((r) => r[n]);
  }
  function u8mat(cv, r, c, u8) { const m = new cv.Mat(r, c, cv.CV_8UC1); m.data.set(u8); return m; }
  const median = (arr) => { const a = Float32Array.from(arr).sort(); return a.length ? a[a.length >> 1] : NaN; };

  function sourceToCanvas(src) {
    const w0 = src.naturalWidth || src.videoWidth || src.width;
    const h0 = src.naturalHeight || src.videoHeight || src.height;
    const s = Math.min(1, MAX_DIM / Math.max(w0, h0));
    const c = document.createElement('canvas');
    c.width = Math.round(w0 * s); c.height = Math.round(h0 * s);
    const g = c.getContext('2d', { willReadFrequently: true });
    g.imageSmoothingQuality = 'high';
    g.drawImage(src, 0, 0, c.width, c.height);
    return c;
  }

  async function decode(file) {
    if (file instanceof Blob) {
      if (global.createImageBitmap) {
        try { return await createImageBitmap(file, { imageOrientation: 'from-image' }); } catch (e) { /* fall through */ }
      }
      const url = URL.createObjectURL(file);
      try { return await decodeURL(url); } finally { URL.revokeObjectURL(url); }
    }
    return decodeURL(file);
  }
  function decodeURL(url) {
    return new Promise((res, rej) => {
      const im = new Image();
      im.onload = () => res(im); im.onerror = () => rej(new Error('Could not read that image'));
      im.src = url;
    });
  }

  /* ---------- marker detection ---------- */
  function detectMarkers(cv, gray) {
    const dict = cv.getPredefinedDictionary(cv.DICT_4X4_50);
    const params = new cv.aruco_DetectorParameters();
    params.cornerRefinementMethod = cv.CORNER_REFINE_SUBPIX;
    params.cornerRefinementWinSize = 5;
    params.adaptiveThreshWinSizeMax = 53;
    const refine = new cv.aruco_RefineParameters(10, 3, true);
    const det = new cv.aruco_ArucoDetector(dict, params, refine);
    const corners = new cv.MatVector(), ids = new cv.Mat(), rej = new cv.MatVector();
    det.detectMarkers(gray, corners, ids, rej);
    const found = {};
    for (let i = 0; i < ids.rows * ids.cols; i++) {
      const id = ids.intAt ? ids.intAt(i) : ids.data32S[i];
      const m = corners.get(i);
      const p = Array.from(m.data32F);  // 8 floats: TL TR BR BL
      found[id] = [[p[0], p[1]], [p[2], p[3]], [p[4], p[5]], [p[6], p[7]]];
      m.delete();
    }
    const nRej = rej.size();
    corners.delete(); ids.delete(); rej.delete(); det.delete(); refine.delete(); params.delete(); dict.delete && dict.delete();
    return { found, nRej };
  }

  function markerCornersMM(L, k) {
    const [cx, cy] = L.centers[k], h = L.marker / 2;
    return [[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]];
  }
  const CORNER_NAMES = ['top-left', 'top-right', 'bottom-right', 'bottom-left'];

  /* ---------- paper-edge scale check ---------- */
  // edge position (mm) along a 1D profile ordered from table -> paper (or reversed via sign), subpixel
  function findEdge(profile, x0mm, tableSide) {
    // profile: Float32Array of medians sampled each 1/PPM mm starting at x0mm.
    const n = profile.length;
    const q = Math.round(2 * PPM);
    const mean = (a, b) => { let s = 0; for (let i = a; i < b; i++) s += profile[i]; return s / Math.max(1, b - a); };
    let tbl, ppr;
    if (tableSide < 0) { tbl = mean(0, q * 2); ppr = mean(n - q * 1.5 | 0, n); }
    else { tbl = mean(n - q * 2, n); ppr = mean(0, q * 1.5 | 0); }
    const contrast = ppr - tbl;
    if (contrast < 28) return null; // table not darker than paper by enough
    const mid = (ppr + tbl) / 2;
    // find crossing nearest the expected location (middle of window)
    let best = null;
    for (let i = 1; i < n; i++) {
      const a = profile[i - 1], b = profile[i];
      const cross = tableSide < 0 ? (a < mid && b >= mid) : (a >= mid && b < mid);
      if (cross) {
        const t = (mid - a) / (b - a);
        const pos = x0mm + (i - 1 + t) / PPM;
        const d = Math.abs(i - n / 2);
        if (!best || d < best.d) best = { pos, d };
      }
    }
    if (!best) return null;
    // sharpness: 10-90% rise must be < 3 mm
    return { pos: best.pos, contrast };
  }

  function paperEdges(warpedGray, W, H, L) {
    // warpedGray: Uint8Array of the whole warped image (width ww)
    const ww = Math.round((L.pageW + 2 * PAD) * PPM);
    const px = (xmm) => Math.round((xmm + PAD) * PPM);
    const g = (x, y) => warpedGray[y * ww + x];
    const out = {};
    const win = [-14, 4]; // mm window into/out of the page
    // left & right: median over rows 46..250 (blocks of spine and right column are inside the page, not in window)
    const rows = [], cols = [];
    for (let y = 50; y <= L.pageH - 50; y += 1 / PPM * 2) rows.push(Math.round((y + PAD) * PPM));
    for (let x = L.zone.x0 + 4; x <= L.zone.x1 - 4; x += 1 / PPM * 2) cols.push(Math.round((x + PAD) * PPM));
    const prof = (n) => new Float32Array(n);
    // left
    {
      const a = px(win[0]), b = px(win[1]); const p = prof(b - a);
      for (let x = a; x < b; x++) p[x - a] = median(rows.map((y) => g(x, y)));
      out.left = findEdge(p, win[0], -1);
    }
    { // right
      const a = px(L.pageW - win[1]), b = px(L.pageW - win[0]); const p = prof(b - a);
      for (let x = a; x < b; x++) p[x - a] = median(rows.map((y) => g(x, y)));
      out.right = findEdge(p, L.pageW - win[1], +1);
    }
    { // top
      const a = px(win[0]), b = px(win[1]); const p = prof(b - a);
      for (let y = a; y < b; y++) p[y - a] = median(cols.map((x) => g(x, y)));
      out.top = findEdge(p, win[0], -1);
    }
    { // bottom
      const a = px(L.pageH - win[1]), b = px(L.pageH - win[0]); const p = prof(b - a);
      for (let y = a; y < b; y++) p[y - a] = median(cols.map((x) => g(x, y)));
      out.bottom = findEdge(p, L.pageH - win[1], +1);
    }
    return out;
  }

  /* ---------- main ---------- */
  async function analyze(source, opts) {
    opts = opts || {};
    const cv = await loadCV();
    const layouts = await loadLayouts(opts.layoutUrl);
    const t0 = performance.now();
    const img = await decode(source);
    const canvas = sourceToCanvas(img);
    if (img.close) img.close();
    const res = { ok: false, checks: {}, ms: 0 };
    const mats = [];
    const keep = (m) => { mats.push(m); return m; };
    try {
      const rgba = keep(cv.imread(canvas));
      const gray = keep(new cv.Mat());
      cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);

      // 1. markers
      const { found, nRej } = detectMarkers(cv, gray);
      let best = null;
      for (const key of Object.keys(layouts)) {
        const L = layouts[key];
        const n = L.ids.filter((id) => found[id]).length;
        if (!best || n > best.n) best = { L, n };
      }
      const L = best.L;
      res.layout = L.name; res.checks.markersFound = best.n;
      if (best.n < 4) {
        const missing = L.ids.map((id, k) => (found[id] ? null : CORNER_NAMES[k])).filter(Boolean);
        res.error = best.n === 0 ? 'no_markers' : 'markers_missing';
        res.message = best.n === 0
          ? 'We can\u2019t see the SIZZR corner markers. Print the template at 100%, put it flat on the floor, and get all four black corner squares in the photo \u2014 in good light, with nothing covering them.'
          : `We can only see ${best.n} of the 4 corner markers (missing: ${missing.join(', ')}). Make sure all four black squares are fully in the photo and not covered by your foot, hand or a shadow.`;
        res.checks.markersMissing = missing;
        return finish(res, t0);
      }
      // 2. homography image -> mm canvas
      const imgPts = [], mmPts = [], mmNominal = [];
      L.ids.forEach((id, k) => {
        const cm = markerCornersMM(L, k);
        for (let c = 0; c < 4; c++) {
          imgPts.push(found[id][c][0], found[id][c][1]);
          mmPts.push((cm[c][0] + PAD) * PPM, (cm[c][1] + PAD) * PPM);
          mmNominal.push(cm[c]);
        }
      });
      const srcM = keep(cv.matFromArray(16, 1, cv.CV_32FC2, imgPts));
      const dstM = keep(cv.matFromArray(16, 1, cv.CV_32FC2, mmPts));
      const Hm = keep(cv.findHomography(srcM, dstM, 0));
      if (Hm.empty()) { res.error = 'homography'; res.message = 'Couldn\u2019t work out the camera angle from the markers. Try another photo, a bit more from above.'; return finish(res, t0); }
      // reprojection error (in mm)
      const proj = keep(new cv.Mat());
      cv.perspectiveTransform(srcM, proj, Hm);
      let maxErr = 0, sumErr = 0;
      for (let i = 0; i < 16; i++) {
        const dx = proj.data32F[i * 2] / PPM - PAD - mmNominal[i][0];
        const dy = proj.data32F[i * 2 + 1] / PPM - PAD - mmNominal[i][1];
        const e = Math.hypot(dx, dy); maxErr = Math.max(maxErr, e); sumErr += e;
      }
      res.checks.reprojMaxMm = +maxErr.toFixed(2); res.checks.reprojMeanMm = +(sumErr / 16).toFixed(2);
      // markers apparent size: pixels per mm in photo
      const m0 = found[L.ids[0]];
      const pxPerMm = Math.hypot(m0[1][0] - m0[0][0], m0[1][1] - m0[0][1]) / L.marker;
      res.checks.photoPxPerMm = +pxPerMm.toFixed(2);
      if (pxPerMm < 1.8) {
        res.error = 'too_far'; res.message = 'The sheet looks too small in the photo. Move in closer (about 40\u201350 cm above the sheet) so it fills the frame.';
        return finish(res, t0);
      }
      if (maxErr > MAX_REPROJ_MM) {
        res.error = 'not_flat'; res.message = 'The markers don\u2019t line up the way a flat, 100% print should (off by ' + maxErr.toFixed(1) + ' mm). Make sure the sheet is flat \u2014 tape the corners down \u2014 and the photo is sharp.';
        return finish(res, t0);
      }
      const ww = Math.round((L.pageW + 2 * PAD) * PPM), wh = Math.round((L.pageH + 2 * PAD) * PPM);
      const warped = keep(new cv.Mat());
      cv.warpPerspective(rgba, warped, Hm, new cv.Size(ww, wh), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 255));
      const wgray = keep(new cv.Mat());
      cv.cvtColor(warped, wgray, cv.COLOR_RGBA2GRAY);

      // 3. print-scale check from the paper edges
      const edges = paperEdges(wgray.data, ww, wh, L);
      const sx = edges.left && edges.right ? L.pageW / (edges.right.pos - edges.left.pos) : null;
      const sy = edges.top && edges.bottom ? L.pageH / (edges.bottom.pos - edges.top.pos) : null;
      res.checks.edges = { left: edges.left && +edges.left.pos.toFixed(2), right: edges.right && +edges.right.pos.toFixed(2), top: edges.top && +edges.top.pos.toFixed(2), bottom: edges.bottom && +edges.bottom.pos.toFixed(2) };
      const sc = [sx, sy].filter((v) => v && v > 0.8 && v < 1.25);
      if (sc.length) {
        const s = sc.reduce((a, b) => a + b, 0) / sc.length;
        res.checks.printScale = +s.toFixed(4); res.checks.printScaleAxes = [sx && +sx.toFixed(4), sy && +sy.toFixed(4)];
        res.checks.scaleVerified = true;
        if (Math.abs(s - 1) > SCALE_TOL) {
          res.error = 'print_scaled';
          res.message = `This print looks ${s < 1 ? 'shrunk' : 'enlarged'} to about ${(s * 100).toFixed(1)}% (needs to be 100% \u00b1 2%). Print the PDF again with scaling set to \u201cActual size / 100%\u201d (not \u201cFit to page\u201d) and check the printed ruler reads 100 mm.`;
          return finish(res, t0);
        }
      } else {
        res.checks.scaleVerified = false;
      }

      // 4. foot segmentation inside the clear foot zone
      const seg = segmentFoot(cv, wgray, L, keep);
      if (seg.error) { res.error = seg.error; res.message = seg.message; Object.assign(res.checks, seg.checks || {}); return finish(res, t0); }
      Object.assign(res.checks, seg.checks);
      const meas = seg.meas;
      let corr = 1;
      if (res.checks.scaleVerified && Math.abs(res.checks.printScale - 1) > 0.005) corr = res.checks.printScale;
      res.checks.scaleCorrection = +corr.toFixed(4);
      res.raw = { length_mm: meas.length, width_mm: meas.width };
      meas.length *= corr; meas.width *= corr; meas.heelWidth *= corr;
      res.length_mm = meas.length; res.width_mm = meas.width; res.heelWidth_mm = meas.heelWidth;
      res.ratio = meas.width / meas.length;
      res.widthLabel = widthLabel(res.ratio);
      res.sizes = sizesFor(meas.length);
      res.geom = meas.geom;
      res.warpedCanvas = renderOverlay(cv, warped, L, meas, res);
      res.ok = true;
      if (!res.checks.scaleVerified) res.needsRulerConfirm = true;
      return finish(res, t0);
    } finally {
      mats.forEach((m) => { try { m.delete(); } catch (e) { /* noop */ } });
    }
  }
  function finish(res, t0) { res.ms = Math.round(performance.now() - t0); return res; }

  /* ---------- foot segmentation + measurement ---------- */
  function segmentFoot(cv, wgray, L, keep) {
    const ww = wgray.cols;
    const z = L.zone;
    const X0 = Math.round((z.x0 + PAD) * PPM), X1 = Math.round((z.x1 + PAD) * PPM);
    const Y0 = Math.round((z.y0 + PAD) * PPM), Y1 = Math.round((z.y1 + PAD) * PPM);
    const rw = X1 - X0, rh = Y1 - Y0;
    const roi = keep(wgray.roi(new cv.Rect(X0, Y0, rw, rh)));
    const blur = keep(new cv.Mat());
    cv.GaussianBlur(roi, blur, new cv.Size(0, 0), 1.2 * PPM / 2, 1.2 * PPM / 2); // ~0.6 mm sigma
    // initial paper guess = Otsu bright class
    const otsu = keep(new cv.Mat());
    cv.threshold(blur, otsu, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
    const d = blur.data, o = otsu.data;
    // robust quadratic illumination fit on paper pixels
    const step = 7;
    const pts = [];
    for (let y = 0; y < rh; y += step) for (let x = 0; x < rw; x += step) pts.push([x, y]);
    const feat = (x, y) => { const u = x / rw - 0.5, v = y / rh - 0.5; return [1, u, v, u * u, u * v, v * v]; };
    const F = pts.map(([x, y]) => feat(x, y));
    let sel = pts.map(([x, y]) => o[y * rw + x] === 255);
    let coef = null;
    for (let it = 0; it < 5; it++) {
      const A = [], b = [];
      sel.forEach((s, i) => { if (s) { A.push(F[i]); b.push(d[pts[i][1] * rw + pts[i][0]]); } });
      if (A.length < 200) return { error: 'no_paper', message: 'We can\u2019t see enough white paper around your foot. Use a plain white print and avoid strong shadows across the sheet.' };
      coef = solveLS(A, b, 6);
      const predict = (f) => coef[0] * f[0] + coef[1] * f[1] + coef[2] * f[2] + coef[3] * f[3] + coef[4] * f[4] + coef[5] * f[5];
      sel = pts.map(([x, y], i) => { const p = predict(F[i]); const r = d[y * rw + x] / p; return r > 0.9 && r < 1.12; });
    }
    // normalised image (paper = 1.0)
    const norm = new Float32Array(rw * rh);
    const bgp = new Float32Array(rw * rh);
    for (let y = 0; y < rh; y++) {
      const v = y / rh - 0.5;
      for (let x = 0; x < rw; x++) {
        const u = x / rw - 0.5;
        const p = coef[0] + coef[1] * u + coef[2] * v + coef[3] * u * u + coef[4] * u * v + coef[5] * v * v;
        bgp[y * rw + x] = p;
        norm[y * rw + x] = d[y * rw + x] / Math.max(20, p);
      }
    }
    // foot interior darkness -> adaptive threshold (keeps shadows out of the mask)
    const cnt0 = new Uint8Array(rw * rh);
    for (let i = 0; i < norm.length; i++) cnt0[i] = norm[i] < 0.7 ? 255 : 0;
    const m0 = keep(u8mat(cv, rh, rw, cnt0));
    const inner = keep(new cv.Mat());
    cv.erode(m0, inner, cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(6 * PPM, 6 * PPM)));
    const innerVals = [];
    for (let i = 0; i < inner.data.length; i += 5) if (inner.data[i]) innerVals.push(norm[i]);
    const nInner = innerVals.length;
    const footLevel = nInner > 50 ? median(innerVals) : 0.3;
    const thr = Math.min(0.82, Math.max(0.5, 0.5 * (1 + footLevel) + 0.02));
    const checks = { footLevel: +footLevel.toFixed(3), segThreshold: +thr.toFixed(3) };
    const mk = new Uint8Array(rw * rh);
    for (let i = 0; i < norm.length; i++) mk[i] = norm[i] < thr ? 255 : 0;
    // knock out the printed heel-stop bar (+ posts) so it can't join the heel
    const hb0 = Math.round((L.heelY - 1.3 - z.y0) * PPM), hb1 = Math.round((L.heelY + 1.3 - z.y0) * PPM);
    for (let y = Math.max(0, hb0); y < Math.min(rh, hb1 + 1); y++) mk.fill(0, y * rw, (y + 1) * rw);
    const mask0 = keep(u8mat(cv, rh, rw, mk));
    const opened = keep(new cv.Mat());
    cv.morphologyEx(mask0, opened, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(Math.round(2.5 * PPM), Math.round(2.5 * PPM))));
    // largest component
    const labels = keep(new cv.Mat()), stats = keep(new cv.Mat()), cents = keep(new cv.Mat());
    const nl = cv.connectedComponentsWithStats(opened, labels, stats, cents, 8);
    let bi = -1, ba = 0;
    for (let i = 1; i < nl; i++) { const a = stats.intAt(i, cv.CC_STAT_AREA); if (a > ba) { ba = a; bi = i; } }
    const areaMm2 = ba / (PPM * PPM);
    checks.footAreaCm2 = +(areaMm2 / 100).toFixed(1);
    if (bi < 0 || areaMm2 < 6000) {
      return { error: 'no_foot', message: 'We can\u2019t find your foot on the sheet. Stand with your foot inside the open area, heel against the heel-stop line, and wear a dark sock \u2014 white socks blend into the paper.', checks };
    }
    const lab = labels.data32S;
    const blob = new Uint8Array(rw * rh);
    for (let i = 0; i < blob.length; i++) blob[i] = lab[i] === bi ? 255 : 0;
    // fill holes: flood fill background from the corner of an inverted copy
    const bm = keep(u8mat(cv, rh, rw, blob));
    const cont = keep(new cv.MatVector()), hier = keep(new cv.Mat());
    cv.findContours(bm, cont, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE);
    const filled = keep(cv.Mat.zeros(rh, rw, cv.CV_8UC1));
    cv.drawContours(filled, cont, -1, new cv.Scalar(255), -1);
    const fd = filled.data;
    // bounds / touching
    let xmin = rw, xmax = -1, ymin = rh, ymax = -1;
    const rowMin = new Int32Array(rh).fill(-1), rowMax = new Int32Array(rh).fill(-1);
    for (let y = 0; y < rh; y++) {
      const base = y * rw;
      for (let x = 0; x < rw; x++) if (fd[base + x]) {
        if (rowMin[y] < 0) rowMin[y] = x;
        rowMax[y] = x;
      }
      if (rowMin[y] >= 0) { ymin = Math.min(ymin, y); ymax = Math.max(ymax, y); xmin = Math.min(xmin, rowMin[y]); xmax = Math.max(xmax, rowMax[y]); }
    }
    const touchTop = ymin <= 1, touchSide = xmin <= 1 || xmax >= rw - 2;
    if (touchTop) return { error: 'too_long', message: `Your toes run off the top of the clear area \u2014 this ${L.name} sheet fits feet up to about ${(L.maxFootLen / 10).toFixed(1)} cm. Use the bigger A3 template for longer feet.`, checks };
    if (touchSide) return { error: 'off_centre', message: 'Your foot runs past the edge of the clear area. Centre it between the black spine on the left and the instructions on the right, heel on the line.', checks };
    // length: heel-most to toe-most (along the sheet's long axis)
    const lenPx = ymax - ymin + 1;
    const length = lenPx / PPM;
    // width: widest row in forefoot band 55-90% from heel, median-smoothed
    const wRow = new Float32Array(rh);
    for (let y = 0; y < rh; y++) wRow[y] = rowMin[y] >= 0 ? (rowMax[y] - rowMin[y] + 1) : 0;
    const smooth = (y) => { const a = []; for (let k = -3; k <= 3; k++) a.push(wRow[y + k] || 0); a.sort((p, q) => p - q); return a[3]; };
    let bestW = 0, bestY = ymin;
    for (let y = Math.round(ymax - 0.90 * lenPx); y <= Math.round(ymax - 0.55 * lenPx); y++) {
      const w = smooth(y); if (w > bestW) { bestW = w; bestY = y; }
    }
    const width = bestW / PPM;
    // heel width at 15% of length
    const hy = Math.round(ymax - 0.15 * lenPx);
    const heelWidth = smooth(hy) / PPM;
    // longest toe x position (topmost row centre)
    let toeX = 0, n = 0;
    for (let y = ymin; y < ymin + 3; y++) if (rowMin[y] >= 0) { toeX += (rowMin[y] + rowMax[y]) / 2; n++; }
    toeX /= n;
    // contour for overlay (mm in page coords)
    const cmat = cont.get(0); const c32 = cmat.data32S; const outline = [];
    for (let i = 0; i < c32.length; i += 2) outline.push([(c32[i] + X0) / PPM - PAD, (c32[i + 1] + Y0) / PPM - PAD]);
    cmat.delete();
    const toMM = (xp, yp) => [(xp + X0) / PPM - PAD, (yp + Y0) / PPM - PAD];
    const geom = {
      heelY: (ymax + 1 + Y0) / PPM - PAD, toeY: (ymin + Y0) / PPM - PAD, toeX: toMM(toeX, 0)[0],
      ballY: (bestY + 0.5 + Y0) / PPM - PAD, ballX0: (rowMin[bestY] + X0) / PPM - PAD, ballX1: (rowMax[bestY] + 1 + X0) / PPM - PAD,
      heelRowY: (hy + 0.5 + Y0) / PPM - PAD, heelX0: (rowMin[hy] + X0) / PPM - PAD, heelX1: (rowMax[hy] + 1 + X0) / PPM - PAD,
      xmin: (xmin + X0) / PPM - PAD, xmax: (xmax + 1 + X0) / PPM - PAD, outline,
    };
    return { checks, meas: { length, width, heelWidth, geom } };
  }

  /* ---------- overlay (top-down, mm-scaled, brand-styled) ---------- */
  function renderOverlay(cv, warped, L, meas, res) {
    const S = 3.2;                       // output px per mm
    const out = document.createElement('canvas');
    out.width = Math.round(L.pageW * S); out.height = Math.round(L.pageH * S);
    const g = out.getContext('2d');
    // draw the warped page region
    const tmp = document.createElement('canvas'); tmp.width = warped.cols; tmp.height = warped.rows;
    tmp.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(warped.data), warped.cols, warped.rows), 0, 0);
    g.imageSmoothingQuality = 'high';
    g.drawImage(tmp, PAD * PPM, PAD * PPM, L.pageW * PPM, L.pageH * PPM, 0, 0, out.width, out.height);
    const P = (x, y) => [x * S, y * S];
    const G = meas.geom;
    // foot outline (white halo + black line)
    const path = () => { g.beginPath(); G.outline.forEach(([x, y], i) => { const [a, b] = P(x, y); i ? g.lineTo(a, b) : g.moveTo(a, b); }); g.closePath(); };
    g.lineJoin = 'round';
    path(); g.lineWidth = 5; g.strokeStyle = '#fff'; g.stroke();
    path(); g.lineWidth = 2; g.strokeStyle = '#000'; g.stroke();
    const line = (x1, y1, x2, y2, w, col, dash) => { g.beginPath(); g.setLineDash(dash || []); g.moveTo(...P(x1, y1)); g.lineTo(...P(x2, y2)); g.lineWidth = w; g.strokeStyle = col; g.stroke(); g.setLineDash([]); };
    const dual = (x1, y1, x2, y2, dash) => { line(x1, y1, x2, y2, 5, '#fff', dash); line(x1, y1, x2, y2, 2, '#000', dash); };
    // extension lines at heel & toe
    const lx = Math.max(L.zone.x0 + 6, G.xmin - 14);
    dual(lx - 5, G.heelY, G.xmax + 6, G.heelY, [4, 4]);
    dual(lx - 5, G.toeY, G.xmax + 6, G.toeY, [4, 4]);
    // length dimension line
    dual(lx, G.toeY, lx, G.heelY);
    const tick = (x, y) => dual(x - 3, y, x + 3, y);
    tick(lx, G.toeY); tick(lx, G.heelY);
    // width dimension
    dual(G.ballX0, G.ballY, G.ballX1, G.ballY);
    dual(G.ballX0, G.ballY - 3, G.ballX0, G.ballY + 3); dual(G.ballX1, G.ballY - 3, G.ballX1, G.ballY + 3);
    // pills
    const pill = (txt, cx, cy, rot) => {
      g.save(); g.translate(...P(cx, cy)); if (rot) g.rotate(rot);
      g.font = '800 italic ' + Math.round(5.6 * S) + 'px "Barlow Condensed", "Arial Narrow", sans-serif';
      const w = g.measureText(txt).width + 3.2 * S, h = 7.4 * S;
      g.fillStyle = '#00E5FF'; g.strokeStyle = '#000'; g.lineWidth = 2;
      g.beginPath(); g.rect(-w / 2, -h / 2, w, h); g.fill(); g.stroke();
      g.fillStyle = '#000'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(txt, 0, 0.5 * S);
      g.restore();
    };
    pill(`${res.length_mm.toFixed(0)} mm`, lx, (G.toeY + G.heelY) / 2, -Math.PI / 2);
    pill(`${res.width_mm.toFixed(0)} mm`, (G.ballX0 + G.ballX1) / 2, G.ballY, 0);
    return out;
  }

  global.SIZZR = { analyze, loadCV, loadLayouts, sizesFor, widthLabel, PPM, PAD, SCALE_TOL };
})(window);
