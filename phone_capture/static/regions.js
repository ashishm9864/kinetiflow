// KinetiFlow phone app, feature D: mark the measurement regions and the application time.
// app-auto: these screens are now the fallback, used only when the Mac's automatic boxes are not sure
// (or, for the start time alone, when no start was found); see auto.js.
// Regions are [x, y, width, height] in whole pixels of the decoded video frame, exactly as on the
// desktop page. Frames come from the Mac as JPEG, read with the same decoder as the analysis.
'use strict';

const REGIONS = ['test', 'control', 'background', 'grey'];
const REGION_TEXT = { test: 'Test line', control: 'Control / reference zone', background: 'Membrane background', grey: 'Grey reference' };
const REGION_SHORT = { test: 'Test', control: 'Control', background: 'Backgr.', grey: 'Grey' };
const REGION_COLOUR = { test: '#c2185b', control: '#1565c0', background: '#2e7d32', grey: '#ef6c00' };
const REGION_DASH = { test: [], control: [8, 4], background: [3, 4], grey: [10, 4] };

// ------------------------------------------------------------------ fetching frames
function tokenHeaders() { return TOKEN ? { 'X-KinetiFlow-Token': TOKEN } : {}; }

async function fetchFrame(runId, params = {}) {
  const query = new URLSearchParams(params).toString();
  const response = await fetch(`/api/m/runs/${runId}/frame${query ? '?' + query : ''}`,
    { headers: tokenHeaders(), credentials: 'same-origin' });
  if (!response.ok) {
    let message = `The Mac answered ${response.status}.`;
    try { message = (await response.json()).error || message; } catch (_) { /* not JSON */ }
    throw new Error(message);
  }
  const url = URL.createObjectURL(await response.blob());
  const img = new Image();
  await new Promise((resolve, reject) => {
    img.onload = resolve;
    img.onerror = () => reject(new Error('The frame could not be shown.'));
    img.src = url;
  });
  const size = (response.headers.get('X-Frame-Size') || '0x0').split('x').map(Number);
  return { img, url, time: Number(response.headers.get('X-Frame-Time')), width: size[0], height: size[1] };
}

// ------------------------------------------------------------------ frame viewer with zoom and rectangles
// Shows (part of) one frame on a canvas. All coordinates are original frame pixels; the canvas only
// maps them to the screen. Dragging either zooms to the dragged box or draws a region.
class FrameViewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.img = null; this.W = 0; this.H = 0; this.view = null;
    this.shapes = []; this.tool = 'zoom'; this.onRect = null; this.anchor = null; this.drag = null;
    canvas.style.touchAction = 'none';
    canvas.addEventListener('pointerdown', e => this.down(e));
    canvas.addEventListener('pointermove', e => this.move(e));
    canvas.addEventListener('pointerup', e => this.up(e));
    canvas.addEventListener('pointercancel', () => { this.anchor = this.drag = null; this.draw(); });
    window.addEventListener('resize', () => this.layout());
  }
  setImage(img, W, H, { keepView = true } = {}) {
    const sameSize = W === this.W && H === this.H;
    this.img = img; this.W = W; this.H = H;
    if (!keepView || !sameSize || !this.view) this.view = [0, 0, W, H];
    this.layout();
  }
  whole() { if (this.W) { this.view = [0, 0, this.W, this.H]; this.layout(); } }
  zoomTo(rect, minSize = 24) {
    let [x, y, w, h] = rect;
    w = Math.max(w, minSize); h = Math.max(h, minSize);
    // Keep the shape between 1:2 and 2:1 so the canvas stays usable on a phone screen.
    if (w > 2 * h) { y -= (w / 2 - h) / 2; h = w / 2; }
    if (h > 2 * w) { x -= (h / 2 - w) / 2; w = h / 2; }
    w = Math.min(w, this.W); h = Math.min(h, this.H);
    x = Math.min(Math.max(0, x), this.W - w); y = Math.min(Math.max(0, y), this.H - h);
    this.view = [x, y, w, h];
    this.layout();
  }
  layout() {
    if (!this.img || !this.canvas.parentElement) return;
    const [, , vw, vh] = this.view;
    const maxW = this.canvas.parentElement.clientWidth || 320;
    const maxH = Math.max(240, window.innerHeight * 0.6);
    let cssW = maxW, cssH = maxW * vh / vw;
    if (cssH > maxH) { cssH = maxH; cssW = cssH * vw / vh; }
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    this.canvas.style.width = cssW + 'px'; this.canvas.style.height = cssH + 'px';
    this.canvas.width = Math.round(cssW * dpr); this.canvas.height = Math.round(cssH * dpr);
    this.draw();
  }
  scale() { return this.canvas.width / this.view[2]; }
  toFrame(e) {
    const r = this.canvas.getBoundingClientRect();
    const [vx, vy, vw, vh] = this.view;
    const x = vx + (e.clientX - r.left) / r.width * vw, y = vy + (e.clientY - r.top) / r.height * vh;
    return [Math.round(Math.min(this.W, Math.max(0, x))), Math.round(Math.min(this.H, Math.max(0, y)))];
  }
  down(e) { if (!this.img) return; this.anchor = this.toFrame(e); this.canvas.setPointerCapture(e.pointerId); }
  move(e) {
    if (!this.anchor) return;
    const p = this.toFrame(e), a = this.anchor;
    this.drag = [Math.min(a[0], p[0]), Math.min(a[1], p[1]), Math.abs(a[0] - p[0]), Math.abs(a[1] - p[1])];
    this.draw();
  }
  up(e) {
    if (!this.anchor) return;
    const rect = this.drag, tapped = !rect || rect[2] * this.scale() < 12 && rect[3] * this.scale() < 12;
    const at = this.anchor;
    this.anchor = this.drag = null;
    if (this.tool === 'zoom') {
      if (tapped) {                                  // a tap zooms in two times around that point
        const [, , vw, vh] = this.view;
        this.zoomTo([at[0] - vw / 4, at[1] - vh / 4, vw / 2, vh / 2]);
      } else this.zoomTo(rect);
    } else if (!tapped && rect[2] > 0 && rect[3] > 0 && this.onRect) {
      this.onRect(this.tool, rect);
    }
    this.draw();
  }
  draw() {
    if (!this.img) return;
    const ctx = this.canvas.getContext('2d'), [vx, vy, vw, vh] = this.view, s = this.scale();
    const k = this.img.naturalWidth / this.W;        // the JPEG may be smaller than the frame
    ctx.imageSmoothingEnabled = s < 2;               // show real pixels when zoomed in far
    ctx.fillStyle = '#222'; ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.drawImage(this.img, vx * k, vy * k, vw * k, vh * k, 0, 0, this.canvas.width, this.canvas.height);
    const dpr = this.canvas.width / parseFloat(this.canvas.style.width || this.canvas.width);
    const shapes = this.shapes.slice();
    if (this.drag) shapes.push({ rect: this.drag, colour: this.tool === 'zoom' ? '#ffffff' : REGION_COLOUR[this.tool],
      dash: [6, 4], label: this.tool === 'zoom' ? 'zoom' : '' });
    for (const shape of shapes) {
      const [x, y, w, h] = shape.rect;
      ctx.save();
      ctx.globalAlpha = shape.faint ? 0.45 : 1;
      ctx.strokeStyle = shape.colour; ctx.lineWidth = 2 * dpr;
      ctx.setLineDash((shape.dash || []).map(v => v * dpr));
      ctx.strokeRect((x - vx) * s, (y - vy) * s, w * s, h * s);
      if (shape.label) {
        ctx.setLineDash([]);
        ctx.font = `${Math.round(12 * dpr)}px -apple-system, sans-serif`;
        const tx = Math.max(2, (x - vx) * s), ty = Math.max(12 * dpr, (y - vy) * s - 4 * dpr);
        ctx.lineWidth = 3 * dpr; ctx.strokeStyle = 'rgba(0,0,0,0.75)'; ctx.strokeText(shape.label, tx, ty);
        ctx.fillStyle = shape.colour === '#ffffff' ? '#fff' : '#fff'; ctx.fillText(shape.label, tx, ty);
      }
      ctx.restore();
    }
  }
}

// ------------------------------------------------------------------ region state
// STATE.marks = { runId, width, height, firstFrameTime, regions: {A: {...}, B: {...}}, appTime: {A, B} }
function blankMarks(runId) { return { runId, width: 0, height: 0, regions: { A: {}, B: {} }, appTime: { A: null, B: null } }; }
function saveDraft() {
  try { localStorage.setItem('kf_marks_' + STATE.marks.runId, JSON.stringify(STATE.marks)); } catch (_) { /* private mode */ }
}
function loadDraft(runId) {
  try { const d = JSON.parse(localStorage.getItem('kf_marks_' + runId) || 'null'); if (d && d.regions) return d; } catch (_) { /* ignore */ }
  return blankMarks(runId);
}
const overlaps = (a, b) => a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];

// Problems with one cassette's regions, in words (the Mac checks again with the analysis's own rule).
function cassetteProblems(pos) {
  const r = STATE.marks.regions[pos] || {}, marked = REGIONS.filter(n => r[n]);
  if (pos === 'B' && marked.length === 0) return [];
  const problems = REGIONS.filter(n => !r[n]).map(n => `${REGION_TEXT[n]} not marked`);
  for (let i = 0; i < marked.length; i++)
    for (let j = i + 1; j < marked.length; j++)
      if (overlaps(r[marked[i]], r[marked[j]])) problems.push(`${REGION_TEXT[marked[i]]} overlaps ${REGION_TEXT[marked[j]]}`);
  return problems;
}
const cassetteUsed = pos => pos === 'A' || REGIONS.some(n => STATE.marks.regions.B[n]);

// ------------------------------------------------------------------ regions screen
let regionViewer = null, regionPos = 'A', regionTool = 'test', nudgeStep = 1;

function regionShapes() {
  const shapes = [];
  for (const pos of ['A', 'B']) {
    for (const name of REGIONS) {
      const rect = STATE.marks.regions[pos][name];
      if (rect) shapes.push({ rect, colour: REGION_COLOUR[name], dash: REGION_DASH[name],
        label: `${pos} ${REGION_SHORT[name]}`, faint: pos !== regionPos });
    }
  }
  return shapes;
}

function renderRegions() {
  regionViewer.tool = regionTool;
  regionViewer.shapes = regionShapes();
  regionViewer.draw();
  for (const b of document.querySelectorAll('#cassette-tabs button')) b.classList.toggle('on', b.dataset.pos === regionPos);
  for (const b of document.querySelectorAll('#region-tools button')) {
    b.classList.toggle('on', b.dataset.tool === regionTool);
    if (REGION_COLOUR[b.dataset.tool]) b.style.borderBottomColor = REGION_COLOUR[b.dataset.tool];
  }
  $('region-hint').textContent = regionTool === 'zoom'
    ? 'Zoom: drag a box around the cassette, or tap to zoom in. "Whole frame" goes back.'
    : `Drag over the frame to mark the ${REGION_TEXT[regionTool].toLowerCase()} of Cassette ${regionPos}.`;
  const list = $('region-list');
  list.replaceChildren();
  for (const name of REGIONS) {
    const rect = STATE.marks.regions[regionPos][name];
    const li = document.createElement('li');
    li.className = rect ? 'yes' : 'no';
    li.innerHTML = '<span></span><span></span>';
    li.firstChild.textContent = REGION_TEXT[name];
    li.firstChild.style.borderLeft = `4px solid ${REGION_COLOUR[name]}`;
    li.firstChild.style.paddingLeft = '8px';
    li.lastChild.textContent = rect ? rect.join(', ') : 'not marked';
    li.onclick = () => { regionTool = name; renderRegions(); };
    list.append(li);
  }
  const problems = cassetteProblems(regionPos).filter(p => !p.endsWith('not marked'));
  const note = $('region-problems');
  note.classList.toggle('hidden', problems.length === 0);
  if (problems.length) setNote(note, problems.join('. ') + '.', 'bad');
  $('nudge-target').textContent = REGION_COLOUR[regionTool] && STATE.marks.regions[regionPos][regionTool]
    ? `${REGION_TEXT[regionTool]}, Cassette ${regionPos}` : 'Choose a marked region first';
  saveDraft();
}

function setRegion(name, rect) {
  STATE.marks.regions[regionPos][name] = rect.map(v => Math.round(v));
  // Go on to the next region that is still missing, so marking is quick.
  const next = REGIONS.find(n => !STATE.marks.regions[regionPos][n]);
  if (next) regionTool = next;
  renderRegions();
}

function nudge(dx, dy, dw, dh) {
  const rect = STATE.marks.regions[regionPos][regionTool];
  if (!rect) return;
  const W = STATE.marks.width, H = STATE.marks.height;
  let [x, y, w, h] = rect;
  w = Math.max(1, w + dw * nudgeStep); h = Math.max(1, h + dh * nudgeStep);
  x = Math.min(Math.max(0, x + dx * nudgeStep), W - w); y = Math.min(Math.max(0, y + dy * nudgeStep), H - h);
  STATE.marks.regions[regionPos][regionTool] = [x, y, Math.min(w, W - x), Math.min(h, H - y)];
  renderRegions();
}

function switchCassette(pos) {
  regionPos = pos;
  const b = STATE.marks.regions.B, a = STATE.marks.regions.A;
  if (pos === 'B' && REGIONS.every(n => !b[n]) && a.grey) {
    b.grey = a.grey.slice();          // one grey patch usually serves both cassettes
    toast('Grey reference copied from Cassette A. Redraw it if Cassette B has its own patch.');
  }
  regionTool = REGIONS.find(n => !STATE.marks.regions[pos][n]) || 'test';
  renderRegions();
}

function toast(text) {
  const el = $('region-toast');
  setNote(el, text, '');
  el.classList.remove('hidden');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.add('hidden'), 6000);
}

async function loadTemplates() {
  const select = $('template-select');
  select.replaceChildren();
  try {
    const { templates } = await api(`/api/m/templates?width=${STATE.marks.width}&height=${STATE.marks.height}`);
    STATE.templates = templates;
    for (const t of templates) {
      const option = document.createElement('option');
      option.value = t.id;
      option.textContent = `${t.device} · ${t.stand}${t.cassettes.B ? ' · A + B' : ' · A'}${t.matches_orientation ? '' : ' (other orientation)'}`;
      select.append(option);
    }
  } catch (_) { STATE.templates = []; }
  $('template-use-row').classList.toggle('hidden', !STATE.templates.length);
  $('template-none').classList.toggle('hidden', STATE.templates.length > 0);
}

function useTemplate() {
  const t = (STATE.templates || []).find(x => x.id === $('template-select').value);
  if (!t) return;
  STATE.marks.regions = { A: Object.assign({}, t.pixels.A || {}), B: Object.assign({}, t.pixels.B || {}) };
  regionPos = 'A'; regionTool = 'zoom';
  renderRegions();
  toast(`Template "${t.device} · ${t.stand}" applied. Check that every box sits on the right part of each cassette; adjust any that do not.`);
}

async function saveTemplate() {
  const device = $('template-device').value.trim(), stand = $('template-stand').value.trim();
  const problems = cassetteProblems('A').concat(cassetteProblems('B'));
  try {
    if (problems.length) throw new Error('Finish the regions first: ' + problems.join('; ') + '.');
    try { localStorage.setItem('kf_device', device); localStorage.setItem('kf_stand', stand); } catch (_) { /* ignore */ }
    const cassettes = { A: STATE.marks.regions.A };
    if (cassetteUsed('B')) cassettes.B = STATE.marks.regions.B;
    const saved = await api('/api/m/templates', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ device, stand, width: STATE.marks.width, height: STATE.marks.height, cassettes }) });
    toast(`Saved as template "${saved.device} · ${saved.stand}". Saving again with the same names replaces it.`);
    await loadTemplates();
  } catch (error) { toast(error.message); }
}

function defaultDevice() {
  try { const d = localStorage.getItem('kf_device'); if (d) return d; } catch (_) { /* ignore */ }
  return /iPhone/.test(navigator.userAgent) ? 'iPhone' : /Android/.test(navigator.userAgent) ? 'Android phone' : 'Phone';
}

window.startRegions = async function (runId) {
  if (!STATE.marks || STATE.marks.runId !== runId) STATE.marks = loadDraft(runId);
  show('regions');
  setNote($('region-status'), 'Loading the first frame from the Mac…', '');
  $('region-status').classList.remove('hidden');
  try {
    const frame = await fetchFrame(runId, { q: 88 });
    STATE.marks.width = frame.width; STATE.marks.height = frame.height;
    STATE.marks.firstFrameTime = frame.time;
    if (!regionViewer) {
      regionViewer = new FrameViewer($('region-canvas'));
      regionViewer.onRect = (tool, rect) => setRegion(tool, rect);
    }
    regionViewer.setImage(frame.img, frame.width, frame.height, { keepView: false });
    $('region-status').classList.add('hidden');
    $('frame-info').textContent = `First frame · ${frame.width} × ${frame.height} pixels`;
    try { $('template-stand').value = localStorage.getItem('kf_stand') || 'Stand 1'; } catch (_) { $('template-stand').value = 'Stand 1'; }
    $('template-device').value = defaultDevice();
    regionPos = 'A';
    regionTool = REGIONS.find(n => !STATE.marks.regions.A[n]) || 'zoom';
    renderRegions();
    loadTemplates();
  } catch (error) {
    setNote($('region-status'), 'Could not load the frame: ' + error.message, 'bad');
  }
};

function regionsDone() {
  const problems = cassetteProblems('A').map(p => 'Cassette A: ' + p)
    .concat(cassetteProblems('B').map(p => 'Cassette B: ' + p));
  if (problems.length) { toast('Not finished yet. ' + problems.join('; ') + '. (Cassette B can be left empty.)'); return; }
  startAppTime();
}

// ------------------------------------------------------------------ application-time screen
let timeViewer = null, timePos = 'A', timeNow = 0, timeRequest = 0, timeTimer = null;

function cassetteBox(pos) {
  // Around the cassette's test, control and background boxes (the grey patch may be elsewhere),
  // extended downwards, where the sample well usually is. "Whole frame" shows everything.
  const rects = ['test', 'control', 'background'].map(n => STATE.marks.regions[pos][n]).filter(Boolean);
  const x0 = Math.min(...rects.map(r => r[0])), y0 = Math.min(...rects.map(r => r[1]));
  const x1 = Math.max(...rects.map(r => r[0] + r[2])), y1 = Math.max(...rects.map(r => r[1] + r[3]));
  const h = Math.max(40, y1 - y0), top = y0 - 0.5 * h, height = 4 * h;
  const width = Math.max(x1 - x0, 0.6 * height);
  return [(x0 + x1) / 2 - width / 2, top, width, height];
}

function timeText(t) { return Number.isFinite(t) ? `${Math.floor(t / 60)}:${(t % 60).toFixed(2).padStart(5, '0')}` : '–'; }

function renderTimeList() {
  const list = $('apptime-list');
  list.replaceChildren();
  for (const pos of ['A', 'B'].filter(cassetteUsed)) {
    const t = STATE.marks.appTime[pos];
    const li = document.createElement('li');
    li.className = t == null ? 'no' : 'yes';
    li.innerHTML = '<span></span><span></span>';
    li.firstChild.textContent = `Cassette ${pos} application time`;
    li.lastChild.textContent = t == null ? 'not set' : `${t.toFixed(3)} s (${timeText(t)})`;
    list.append(li);
  }
  for (const b of document.querySelectorAll('#apptime-tabs button')) {
    b.classList.toggle('on', b.dataset.pos === timePos);
    b.classList.toggle('hidden', !cassetteUsed(b.dataset.pos));
  }
  $('apptime-set').textContent = `Set as application time for Cassette ${timePos}`;
  timeViewer.shapes = REGIONS.filter(n => STATE.marks.regions[timePos][n]).map(n => ({
    rect: STATE.marks.regions[timePos][n], colour: REGION_COLOUR[n], dash: REGION_DASH[n], label: '' }));
  timeViewer.draw();
  saveDraft();
}

function goToTime(t, { immediate = false } = {}) {
  const max = Number($('apptime-slider').max);
  timeNow = Math.min(max, Math.max(0, t));
  $('apptime-slider').value = timeNow;
  $('apptime-now').textContent = `${timeText(timeNow)} (loading)`;
  clearTimeout(timeTimer);
  timeTimer = setTimeout(loadTimeFrames, immediate ? 0 : 250);
}

async function loadTimeFrames() {
  const request = ++timeRequest, runId = STATE.marks.runId, t = timeNow;
  try {
    const frame = await fetchFrame(runId, { t: t.toFixed(3), q: 82 });
    if (request !== timeRequest) return;            // a newer request is on its way
    timeViewer.setImage(frame.img, frame.width, frame.height);
    STATE.frameTime = frame.time;
    $('apptime-now').textContent = `Frame at ${timeText(frame.time)} (${frame.time.toFixed(3)} s)`;
    renderTimeList();
  } catch (error) {
    if (request === timeRequest) $('apptime-now').textContent = 'Could not load the frame: ' + error.message;
    return;
  }
  // Frames around it, cropped to what the large view shows.
  const strip = $('apptime-strip');
  const view = timeViewer.view.map(v => Math.round(v)).join(',');
  const offsets = [-1, -0.5, -0.2, 0.2, 0.5, 1];
  const figures = offsets.map(dt => {
    const fig = document.createElement('figure');
    fig.innerHTML = '<div class="thumb"></div><figcaption></figcaption>';
    fig.lastChild.textContent = (dt > 0 ? '+' : '') + dt + ' s';
    return fig;
  });
  strip.replaceChildren(...figures);
  await Promise.all(offsets.map(async (dt, i) => {
    const want = t + dt;
    if (want < 0) { figures[i].classList.add('hidden'); return; }
    try {
      const thumb = await fetchFrame(runId, { t: want.toFixed(3), w: 220, crop: view, q: 75 });
      if (request !== timeRequest) return;
      figures[i].firstChild.append(thumb.img);
      figures[i].lastChild.textContent = `${dt > 0 ? '+' : ''}${dt} s · ${thumb.time.toFixed(2)}`;
      figures[i].onclick = () => goToTime(thumb.time, { immediate: true });
    } catch (_) { figures[i].classList.add('hidden'); }
  }));
}

function switchTimeCassette(pos) {
  timePos = pos;
  const t = STATE.marks.appTime[pos] ?? STATE.marks.appTime.A ?? timeNow;
  timeViewer.zoomTo(cassetteBox(pos));
  renderTimeList();
  goToTime(t, { immediate: true });
}

function startAppTime() {
  show('apptime');
  const s = STATE.settings || {};
  const duration = (s.prepared_video && s.prepared_video.duration_s) || (s.original && s.original.duration_s) || 1500;
  $('apptime-slider').max = Math.max(1, Math.floor(duration * 10) / 10);
  if (!timeViewer) {
    timeViewer = new FrameViewer($('apptime-canvas'));
    timeViewer.tool = 'zoom';
  }
  timePos = 'A';
  // Start from the first frame so the viewer knows the frame size, then zoom to the cassette.
  fetchFrame(STATE.marks.runId, { q: 60, w: 640 }).then(frame => {
    timeViewer.setImage(frame.img, STATE.marks.width, STATE.marks.height, { keepView: false });
    switchTimeCassette('A');
  }).catch(error => { $('apptime-now').textContent = 'Could not load the frame: ' + error.message; });
}

function appTimeDone() {
  const missing = ['A', 'B'].filter(cassetteUsed).filter(pos => STATE.marks.appTime[pos] == null);
  if (missing.length) {
    $('apptime-now').textContent = `Set the application time for Cassette ${missing.join(' and ')} first.`;
    return;
  }
  if (typeof window.startDetails === 'function') window.startDetails();
}

// ------------------------------------------------------------------ wiring
window.addEventListener('DOMContentLoaded', () => {
  for (const b of document.querySelectorAll('#cassette-tabs button')) b.onclick = () => switchCassette(b.dataset.pos);
  for (const b of document.querySelectorAll('#region-tools button')) b.onclick = () => { regionTool = b.dataset.tool; renderRegions(); };
  $('view-whole').onclick = () => regionViewer && regionViewer.whole();
  $('region-clear').onclick = () => {
    STATE.marks.regions[regionPos] = {};
    regionTool = 'test';
    renderRegions();
  };
  for (const b of document.querySelectorAll('#nudge [data-n]')) {
    const [dx, dy, dw, dh] = b.dataset.n.split(',').map(Number);
    b.onclick = () => nudge(dx, dy, dw, dh);
  }
  $('nudge-step').onchange = () => { nudgeStep = Number($('nudge-step').value); };
  $('template-use').onclick = useTemplate;
  $('template-save').onclick = saveTemplate;
  $('regions-next').onclick = regionsDone;
  $('regions-back').onclick = () => show('auto');

  for (const b of document.querySelectorAll('#apptime-tabs button')) b.onclick = () => switchTimeCassette(b.dataset.pos);
  $('apptime-slider').oninput = () => goToTime(Number($('apptime-slider').value));
  for (const b of document.querySelectorAll('#apptime-steps button')) b.onclick = () => goToTime((STATE.frameTime ?? timeNow) + Number(b.dataset.dt), { immediate: true });
  $('apptime-whole').onclick = () => timeViewer && timeViewer.whole();
  $('apptime-cassette').onclick = () => timeViewer && timeViewer.zoomTo(cassetteBox(timePos));
  $('apptime-set').onclick = () => {
    if (!Number.isFinite(STATE.frameTime)) return;
    STATE.marks.appTime[timePos] = STATE.frameTime;
    // Cassette B usually starts within seconds of A: begin its search at A's time.
    renderTimeList();
    const other = ['A', 'B'].filter(cassetteUsed).find(pos => STATE.marks.appTime[pos] == null);
    if (other) switchTimeCassette(other);
  };
  $('apptime-next').onclick = appTimeDone;
  $('apptime-back').onclick = () => show(STATE.marks && STATE.marks.source === 'auto-start' ? 'auto' : 'regions');
});
