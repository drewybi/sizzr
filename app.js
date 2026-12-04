(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const views = ['home', 'busy', 'error', 'gate', 'result'];
  const show = (v) => { views.forEach((n) => { $(n).hidden = n !== v; }); window.scrollTo({ top: 0, behavior: 'instant' in window ? 'instant' : 'auto' }); };
  let pending = null;   // result awaiting ruler confirmation

  const TITLES = {
    no_markers: 'Can’t see the markers', markers_missing: 'A marker is missing', print_scaled: 'Print is the wrong size',
    too_far: 'Move in closer', not_flat: 'Sheet isn’t flat', homography: 'Camera angle problem', no_foot: 'Can’t find your foot',
    no_paper: 'Not enough white paper', too_long: 'Foot too long for this sheet', off_centre: 'Foot off to one side', decode: 'Couldn’t read that photo',
    ruler_short: 'Print is the wrong size',
  };
  const TIPS = {
    print_scaled: [['Print', 'Choose “Actual size” or “100%” — never “Fit to page”.'], ['Check', 'The printed ruler on the sheet must measure exactly 100 mm.']],
    markers_missing: [['Light', 'Even light, no hard shadows across the corners.'], ['Frame', 'All four black squares inside the photo, nothing covering them.']],
    no_markers: [['Print', 'Black squares need to print crisp and dark.'], ['Frame', 'Hold the phone above the sheet, looking straight down.']],
    no_foot: [['Sock', 'Thin, dark sock — white and pale socks vanish on white paper.'], ['Place', 'Foot inside the open area, heel on the line.']],
    not_flat: [['Flat', 'Tape the corners down on a hard floor — not carpet.']],
    too_far: [['Distance', 'About 40–50 cm above the sheet, sheet filling the frame.']],
    off_centre: [['Align', 'Point your toes straight up the sheet, centred in the open area.']],
  };

  function showError(res) {
    $('errTitle').textContent = TITLES[res.error] || 'Not quite';
    $('errMsg').textContent = res.message || 'Something went wrong reading that photo.';
    const tips = TIPS[res.error] || [['Tip', 'Take the photo from directly above, in good light, with all four black squares visible.']];
    $('errTips').innerHTML = tips.map(([a, b]) => `<div><b>${a}</b>${b}</div>`).join('');
    show('error');
  }

  function showResult(res) {
    $('outLen').textContent = Math.round(res.length_mm);
    $('outWid').textContent = Math.round(res.width_mm);
    $('fitBadge').textContent = res.widthLabel + ' FIT';
    $('outRatio').textContent = res.ratio.toFixed(2);
    $('outHeel').textContent = Math.round(res.heelWidth_mm);
    $('outMondo').textContent = res.sizes.mondo;
    const idx = { NARROW: 0, STANDARD: 1, WIDE: 2 }[res.widthLabel];
    document.querySelectorAll('.gauge .seg').forEach((s, i) => s.classList.toggle('on', i === idx));
    const pos = Math.min(0.98, Math.max(0.02, (res.ratio - 0.32) / (0.43 - 0.32)));
    $('gaugePin').style.left = (pos * 100) + '%';
    const s = res.sizes;
    for (const k of ['AU', 'UK', 'US', 'EU']) { $('m' + k).textContent = s.men[k]; $('w' + k).textContent = s.women[k]; }
    const c = $('overlay'); c.width = res.warpedCanvas.width; c.height = res.warpedCanvas.height;
    c.getContext('2d').drawImage(res.warpedCanvas, 0, 0);
    const ck = res.checks, li = [];
    li.push([true, `All 4 corner markers found (${res.layout} sheet)`]);
    if (ck.scaleVerified) li.push([true, `Print scale ${(ck.printScale * 100).toFixed(1)}% — checked from the sheet edges${ck.scaleCorrection !== 1 ? ' (corrected)' : ''}`]);
    else li.push([false, 'Print scale not checked from the sheet edges — confirmed by your ruler']);
    li.push([ck.reprojMaxMm < 0.8, `Marker alignment error ${ck.reprojMaxMm} mm`]);
    li.push([true, `Photo resolution ${ck.photoPxPerMm} px per mm`]);
    $('checks').innerHTML = li.map(([ok, t]) => `<li class="${ok ? '' : 'warn'}"><b>${ok ? '✓' : '!'}</b><span>${t}</span></li>`).join('');
    show('result');
  }

  async function run(fileOrUrl) {
    show('busy'); $('busyText').textContent = 'Reading your foot…'; $('busySub').textContent = 'Finding markers, flattening the photo, measuring.';
    await new Promise((r) => setTimeout(r, 30));
    try {
      const res = await SIZZR.analyze(fileOrUrl);
      window.__lastResult = res;
      if (!res.ok) return showError(res);
      if (res.needsRulerConfirm) { pending = res; return show('gate'); }
      showResult(res);
    } catch (e) {
      console.error(e);
      showError({ error: 'decode', message: 'We couldn’t read that photo (' + (e && e.message || e) + '). Try taking it again, or pick a JPEG or PNG.' });
    }
  }

  ['fileCamera', 'fileUpload'].forEach((id) => $(id).addEventListener('change', (ev) => {
    const f = ev.target.files && ev.target.files[0]; ev.target.value = '';
    if (f) run(f);
  }));
  document.querySelectorAll('[data-sample]').forEach((b) => b.addEventListener('click', () => run(b.dataset.sample)));
  $('btnRetry').addEventListener('click', () => show('home'));
  $('btnAgain').addEventListener('click', () => show('home'));
  $('gateYes').addEventListener('click', () => { if (pending) { pending.needsRulerConfirm = false; showResult(pending); } });
  $('gateNo').addEventListener('click', () => showError({ error: 'ruler_short', message: 'If the printed 100 mm ruler isn’t 100 mm, the sheet wasn’t printed at actual size. Print it again with scaling set to “Actual size / 100%” and not “Fit to page”.' }));

  // warm up OpenCV + layout as soon as the page is idle
  SIZZR.loadLayouts();
  SIZZR.loadCV().then(() => { $('loadState').textContent = 'Scanner ready · runs entirely on your device'; })
    .catch(() => { $('loadState').textContent = 'Scanner failed to load — refresh the page'; });
})();
