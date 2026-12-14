// KinetiFlow phone app, feature E: run details, analysis on the Mac, and the result.
// The result screen shows only what the existing analysis writes (summary.json and trace.csv),
// with the same labels as the desktop page. No new calls, thresholds or positive/negative labels.
'use strict';

const META_SHARED = ['assay', 'platform', 'lot', 'ns1_lot', 'session', 'date', 'temperature_c', 'relative_humidity_pct', 'notes'];
const SETTING_KEYS = ['endpoint_s', 'early_window_s', 'sample_hz', 'max_grey_drift_dn', 'control_min_contrast_dn'];
const STATUS_TEXT = { ready_for_optical_pilot_comparison: 'Optical comparison available',
  review_recording_quality: 'Review recording quality', incomplete_recording_windows: 'Incomplete recording windows' };
const remember = (key, value) => { try { localStorage.setItem('kf_' + key, value); } catch (_) { /* ignore */ } };
const recall = key => { try { return localStorage.getItem('kf_' + key); } catch (_) { return null; } };
const minutes = s => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`;

// Run details
async function loadProfile() {
  if (!STATE.profile) STATE.profile = await api('/api/m/profile');
  return STATE.profile;
}

function applyPreset(id) {
  const preset = STATE.profile.presets.find(p => p.id === id);
  if (!preset) return;
  for (const key of SETTING_KEYS) $('set-' + key).value = preset[key] ?? '';
  $('preset-text').textContent = presetText(preset);
  updateCoverage();
}

function presetText(p) {
  return `Endpoint ${p.endpoint_s} s after application (window ${p.endpoint_s - 5}–${p.endpoint_s + 5} s) · ` +
    `early window ${p.early_window_s} s · ${p.sample_hz} frame/s analysed · grey drift ≤ ${p.max_grey_drift_dn} DN` +
    (p.control_min_contrast_dn == null ? ' · no control threshold' : ` · control threshold ${p.control_min_contrast_dn} DN`);
}

function currentSettings() {
  const values = {};
  for (const key of SETTING_KEYS) {
    const raw = $('set-' + key).value.trim();
    if (key === 'control_min_contrast_dn') { values[key] = raw === '' ? null : Number(raw); continue; }
    values[key] = Number(raw);
    if (raw === '' || !Number.isFinite(values[key])) throw new Error('Enter ' + key.replaceAll('_', ' ') + '.');
  }
  if (values.endpoint_s <= values.early_window_s) throw new Error('The endpoint must be later than the early window.');
  if ($('meta-platform').value === 'paper_microfluidic_chemical') values.control_min_contrast_dn = null;   // as on the desktop page
  return values;
}

// A hint before analysing: does the video reach the end of the endpoint window for each cassette?
function updateCoverage() {
  const note = $('details-coverage');
  const s = STATE.settings || {}, duration = (s.prepared_video || s.original_video || {}).duration_s;
  const endpoint = Number($('set-endpoint_s').value);
  if (!duration || !Number.isFinite(endpoint)) { note.classList.add('hidden'); return; }
  const short = activeCassettes().filter(pos => STATE.marks.appTime[pos] + endpoint + 5 > duration);
  note.classList.toggle('hidden', short.length === 0);
  if (short.length) setNote(note, `The video ends ${minutes(duration - STATE.marks.appTime[short[0]])} after Cassette ` +
    `${short[0]}'s application, before the end of the endpoint window (${endpoint + 5} s). The analysis will report ` +
    'the endpoint window as incomplete.', 'warn');
}

function activeCassettes() { return ['A', 'B'].filter(cassetteUsed); }

window.startDetails = async function () {
  show('details');
  $('details-error').classList.add('hidden');
  try { await loadProfile(); } catch (error) { setNote($('details-error'), error.message, 'bad'); return; }
  const select = $('preset');
  if (!select.options.length) {
    for (const p of STATE.profile.presets) select.add(new Option(p.label, p.id));
    select.add(new Option('Custom (settings below)', 'custom'));
  }
  const saved = recall('preset');
  select.value = STATE.profile.presets.some(p => p.id === saved) ? saved : STATE.profile.default_preset;
  applyPreset(select.value);
  for (const key of META_SHARED) { const v = recall('meta_' + key); if (v !== null && key !== 'date') $('meta-' + key).value = v; }
  const today = new Date();
  $('meta-date').value = [today.getFullYear(), String(today.getMonth() + 1).padStart(2, '0'), String(today.getDate()).padStart(2, '0')].join('-');
  for (const pos of ['A', 'B']) {
    $('details-' + pos).classList.toggle('hidden', !cassetteUsed(pos));
    const t = STATE.marks.appTime[pos];
    const how = (STATE.marks.how || {})[pos];
    $(`details-${pos}-time`).textContent = t == null ? '' : STATE.marks.source === 'auto'
      ? `Start at ${t.toFixed(1)} s in the video (${how}); boxes placed by the Mac and checked by you.`
      : `Application at ${t.toFixed(3)} s in the video; ${STATE.marks.source === 'auto-start' ? 'boxes placed by the Mac' : 'regions marked'}.`;
  }
  updateCoverage();
};

async function startAnalysis() {
  const error = $('details-error');
  error.classList.add('hidden');
  try {
    const settings = currentSettings();
    const assay = $('meta-assay').value.trim();
    if (!assay) throw new Error('Enter the exact assay product.');
    const shared = {};
    for (const key of META_SHARED) {
      const value = $('meta-' + key).value.trim();
      // Same fields and types as the desktop page; NS1 lot and session only when given.
      if (key === 'temperature_c' || key === 'relative_humidity_pct') shared[key] = value || null;
      else if (key === 'ns1_lot' || key === 'session') { if (value) shared[key] = value; }
      else shared[key] = value;
      if (key !== 'date' && key !== 'notes') remember('meta_' + key, value);
    }
    remember('preset', $('preset').value);
    const cassettes = activeCassettes().map(pos => {
      const runId = $(`meta-${pos}-run_id`).value.trim();
      if (!runId) throw new Error(`Enter the run code for Cassette ${pos}.`);
      return { position: pos, rois: STATE.marks.regions[pos], reaction_start_s: STATE.marks.appTime[pos],
        metadata: { platform: shared.platform, run_id: runId, assay: shared.assay, lot: shared.lot, date: shared.date,
          notes: shared.notes, sample_code: $(`meta-${pos}-sample_code`).value.trim(),
          temperature_c: shared.temperature_c, relative_humidity_pct: shared.relative_humidity_pct,
          ...(shared.ns1_lot ? { ns1_lot: shared.ns1_lot } : {}), ...(shared.session ? { session: shared.session } : {}) } };
    });
    $('details-run').disabled = true;
    await api(`/api/m/runs/${STATE.marks.runId}/analyze`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ preset: $('preset').value, settings, cassettes }) });
    watchAnalysis(STATE.marks.runId);
  } catch (e) {
    setNote(error, e.message, 'bad');
    error.classList.remove('hidden');
  } finally { $('details-run').disabled = false; }
}

// Analysing
async function watchAnalysis(runId) {
  show('analysing');
  const started = Date.now();
  keepAwake(true);
  for (;;) {
    let settings;
    try { settings = await api('/api/m/runs/' + runId); } catch (error) {
      $('analysis-text').textContent = 'Lost contact with the Mac (' + error.message + '). Retrying…';
      await new Promise(r => setTimeout(r, 3000));
      continue;
    }
    STATE.settings = settings;
    const latest = (settings.analyses || []).slice(-1)[0];
    if (!latest) return show('prepared');
    const list = $('analysis-list');
    list.replaceChildren(...latest.cassettes.map(c => {
      const li = document.createElement('li');
      li.className = c.status === 'complete' ? 'yes' : c.status === 'failed' || c.status === 'interrupted' ? 'no' : '';
      li.innerHTML = '<span></span><span></span>';
      li.firstChild.textContent = `Cassette ${c.position} · ${c.metadata.run_id}`;
      li.lastChild.textContent = { queued: 'waiting', running: 'analysing…', complete: 'done', failed: 'failed', interrupted: 'interrupted' }[c.status] || c.status;
      return li;
    }));
    const elapsed = Math.round((Date.now() - started) / 1000);
    $('analysis-text').textContent = `Elapsed ${minutes(elapsed)}. The Mac reads the whole video once per cassette ` +
      '(roughly 1 minute per 20 minutes of 1080p video, per cassette). You can leave this screen; the result is kept on the Mac.';
    if (latest.cassettes.every(c => !['queued', 'running'].includes(c.status))) {
      keepAwake(false);
      return showResult(runId, latest);
    }
    await new Promise(r => setTimeout(r, 2000));
  }
}

// Result
let resultEntry = null, resultPos = 'A';

async function showResult(runId, entry) {
  resultEntry = entry;
  STATE.runId = runId;
  show('result');
  const tabs = $('result-tabs');
  tabs.replaceChildren(...entry.cassettes.map(c => {
    const b = document.createElement('button');
    b.textContent = `${c.position} · ${c.metadata.run_id}`;
    b.dataset.pos = c.position;
    b.onclick = () => renderCassette(runId, c.position);
    return b;
  }));
  tabs.classList.toggle('hidden', entry.cassettes.length < 2);
  renderCassette(runId, entry.cassettes[0].position);
}

function metric(id, value) {
  const el = $(id);
  el.replaceChildren(document.createTextNode(Number.isFinite(value) ? value.toFixed(3) : 'Unavailable'));
  if (Number.isFinite(value)) { const unit = document.createElement('em'); unit.textContent = ' DN'; el.append(unit); }
  el.classList.toggle('na', !Number.isFinite(value));
}

function row(list, name, value) {
  const li = document.createElement('li');
  li.innerHTML = '<span></span><span></span>';
  li.firstChild.textContent = name;
  li.lastChild.textContent = value;
  list.append(li);
}

async function renderCassette(runId, pos) {
  resultPos = pos;
  for (const b of document.querySelectorAll('#result-tabs button')) b.classList.toggle('on', b.dataset.pos === pos);
  const c = resultEntry.cassettes.find(x => x.position === pos);
  $('result-title').textContent = [c.metadata.run_id, c.metadata.assay].filter(Boolean).join(' · ');
  $('result-body').classList.toggle('hidden', c.status !== 'complete');
  const failed = $('result-failed');
  failed.classList.toggle('hidden', c.status === 'complete');
  if (c.status !== 'complete') {
    setNote(failed, `The analysis of Cassette ${pos} did not finish: ${c.error || c.status}`, 'bad');
    renderRecording(c);
    return;
  }
  $('result-status').textContent = 'Loading…';
  let data;
  try { data = await api(`/api/m/runs/${runId}/result/${c.job_id}`); } catch (error) {
    setNote(failed, 'Could not load the result: ' + error.message, 'bad'); failed.classList.remove('hidden'); return;
  }
  if (resultPos !== pos) return;
  const s = data.summary, baseline = s.prefix_persistence_baseline, endpoint = s.endpoint;
  $('result-status').textContent = STATUS_TEXT[s.recording_status] || 'Review recording checks';
  $('result-status').classList.toggle('good', s.recording_status === 'ready_for_optical_pilot_comparison');
  metric('r-early', baseline ? baseline.endpoint_estimate_test_contrast_dn : NaN);
  metric('r-endpoint', endpoint ? endpoint.test_contrast_mean_dn : NaN);
  metric('r-error', baseline && baseline.absolute_error_dn != null ? baseline.absolute_error_dn : NaN);
  $('r-early-cap').textContent = baseline ? `First ${baseline.early_window_s} s · ${baseline.n_observations} tail observations` : 'Early window incomplete or screened';
  $('r-endpoint-cap').textContent = endpoint ? `${endpoint.window_start_s}–${endpoint.window_end_s} s · ${endpoint.n_accepted_frames} accepted frames` : 'Endpoint window incomplete or screened';
  drawChart($('r-chart'), data.trace, s);
  $('r-quality-title').textContent = `Recording checks · ${s.accepted_frames} / ${s.sampled_frames} frames accepted`;
  $('r-quality').textContent = `Early window: ${s.early_window_complete ? 'complete' : 'incomplete'}. Endpoint window: ` +
    `${s.endpoint_window_complete ? 'complete' : 'incomplete'}. Control assessment: ${String(s.control_status || 'unavailable').replaceAll('_', ' ')}.`;
  $('r-warnings').replaceChildren(...(s.warnings || []).map(w => { const li = document.createElement('li'); li.textContent = w; return li; }));
  $('r-limits').replaceChildren(...(s.limitations || []).map(w => { const li = document.createElement('li'); li.textContent = w; return li; }));
  const policy = (s.provenance || {}).policy || {};
  const list = $('r-settings');
  list.replaceChildren();
  row(list, 'Endpoint', `${policy.endpoint_s} s after application`);
  row(list, 'Early window', `${policy.early_window_s} s`);
  row(list, 'Application time in video', `${Number(policy.reaction_start_video_s ?? c.reaction_start_s).toFixed(3)} s`);
  row(list, 'Frames analysed per second', String(policy.sample_hz));
  row(list, 'Grey drift limit', `${policy.max_grey_drift_dn} DN`);
  row(list, 'Control threshold', policy.control_min_contrast_dn == null ? 'none' : `${policy.control_min_contrast_dn} DN`);
  row(list, 'Protocol preset', resultEntry.preset);
  const meta = (s.provenance || {}).metadata || {}, env = meta.ambient_sensor;
  if (env && env.status === 'ok' || env && env.status === 'partial_coverage') {
    const t = env.temperature_c, h = env.relative_humidity_pct;
    row(list, 'Temperature (SHT40)', `${t.mean.toFixed(2)} °C (${t.min.toFixed(2)}–${t.max.toFixed(2)})`);
    row(list, 'Humidity (SHT40)', `${h.mean.toFixed(1)} %RH (${h.min.toFixed(1)}–${h.max.toFixed(1)})`);
    row(list, 'Sensor coverage', `${Math.round(100 * env.coverage_fraction)}% of application → endpoint, ${env.n_readings} readings` +
      (env.status === 'ok' ? '' : ' · too little to fill the run fields'));
  } else if (env) {
    row(list, 'Temperature / humidity (SHT40)', { no_readings_in_window: 'no readings during this run (logger not running?)',
      no_recording_start_time: 'video has no recording time, cannot match the log' }[env.status] || env.status);
  } else if (meta.temperature_c != null || meta.relative_humidity_pct != null) {
    row(list, 'Temperature / humidity (typed)', `${meta.temperature_c ?? '–'} °C · ${meta.relative_humidity_pct ?? '–'} %RH`);
  }
  $('r-zip').href = data.zip ? withToken(data.zip) : '#';
  $('r-zip').classList.toggle('hidden', !data.zip);
  renderRecording(c);
}

function renderRecording(c) {
  const s = STATE.settings || {}, o = s.original || {}, v = s.prepared_video || s.original_video || {}, d = s.device || {};
  const list = $('r-recording');
  list.replaceChildren();
  row(list, 'Recorded with', s.recording_method_text || s.recording_method || 'unknown');
  if (s.label) row(list, 'Label', s.label);
  row(list, 'Phone and browser', [d.platform, d.safari_version ? 'Safari ' + d.safari_version : '', d.android_version ? 'Android ' + d.android_version : '']
    .filter(Boolean).join(' · ') || 'unknown');
  if (v.width) row(list, 'Frame size', `${v.width} × ${v.height}`);
  if (v.codec) row(list, 'Video format', v.codec);
  if (v.fps_nominal) row(list, 'Frame rate', `${Number(v.fps_nominal).toFixed(1)} fps`);
  if (v.bitrate_mbit_s) row(list, 'Bitrate', `${Number(v.bitrate_mbit_s).toFixed(1)} Mbit/s`);
  if (o.duration_s) row(list, 'Length', minutes(o.duration_s));
  if (o.bytes) row(list, 'Size', mb(o.bytes));
  if (o.sha256) row(list, 'Original fingerprint (SHA-256)', o.sha256.slice(0, 16) + '…');
  const prep = s.preparation || {};
  row(list, 'Analysed file', prep.analysis_file === o.file ? 'the original' : `${prep.analysis_file} (${prep.transcoded ? 're-encoded' : 'repackaged'} copy)`);
  row(list, 'Regions (x, y, w, h)', Object.entries(c.rois_xywh).map(([n, r]) => `${n} ${r.join(',')}`).join(' · '));
  const check = s.recompression || null;
  const warn = $('r-recompressed');
  warn.classList.toggle('hidden', !(check && check.warning));
  if (check && check.warning) setNote(warn, `${check.message} (${check.reasons.join('; ')})`, 'warn');
}

// Contrast against time, drawn like the desktop page: shaded early and endpoint windows, test and
// control contrast of accepted frames, the early estimate held constant, ticks for screened-out frames.
function drawChart(canvas, trace, s, opts = {}) {
  const upTo = opts.upTo ?? Infinity;          // Replay draws the curve only up to this time
  const css = canvas.parentElement.clientWidth || 320, cssH = 230, dpr = Math.min(3, window.devicePixelRatio || 1);
  canvas.style.width = css + 'px'; canvas.style.height = cssH + 'px';
  canvas.width = Math.round(css * dpr); canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, css, cssH);
  const rows = trace.t_seconds.map((t, i) => ({ t, test: trace.test_contrast_dn[i], control: trace.control_contrast_dn[i], ok: trace.frame_accepted[i] }))
    .filter(r => Number.isFinite(r.t));
  const policy = (s.provenance || {}).policy || {}, baseline = s.prefix_persistence_baseline;
  const values = rows.filter(r => r.ok).flatMap(r => [r.test, r.control]).filter(Number.isFinite);
  if (baseline && Number.isFinite(baseline.endpoint_estimate_test_contrast_dn)) values.push(baseline.endpoint_estimate_test_contrast_dn);
  if (!rows.length || !values.length) {
    if (upTo === Infinity) $('r-chart-note').textContent = 'No accepted finite optical values available to plot.';
    return;
  }
  const start = Math.min(0, ...rows.map(r => r.t)), end = Math.max(1, ...rows.map(r => r.t));
  const lo0 = Math.min(...values), hi0 = Math.max(...values), pad = Math.max(1, (hi0 - lo0) * 0.12), lo = lo0 - pad, hi = hi0 + pad;
  const L = 40, R = 8, T = 8, B = 34, pw = css - L - R, ph = cssH - T - B;
  const x = t => L + (t - start) / (end - start) * pw, y = v => T + (hi - v) / (hi - lo) * ph;
  const shade = (a, b, colour) => {
    if (!Number.isFinite(a) || !Number.isFinite(b)) return;
    const left = Math.max(start, a), right = Math.min(end, b);
    if (right > left) { ctx.fillStyle = colour; ctx.fillRect(x(left), T, x(right) - x(left), ph); }
  };
  shade(0, policy.early_window_s, '#efefef');
  shade(s.endpoint ? s.endpoint.window_start_s : policy.endpoint_s - 5, s.endpoint ? s.endpoint.window_end_s : policy.endpoint_s + 5, '#e2e2e2');
  ctx.font = '10px -apple-system, sans-serif'; ctx.fillStyle = '#7f7f7f'; ctx.strokeStyle = '#e4e4e4'; ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const v = lo + (hi - lo) * i / 4;
    ctx.beginPath(); ctx.moveTo(L, y(v)); ctx.lineTo(css - R, y(v)); ctx.stroke();
    ctx.fillText(v.toFixed(1), L - 5, y(v) + 3);
  }
  ctx.textAlign = 'center';
  for (let i = 0; i <= 4; i++) { const t = start + (end - start) * i / 4; ctx.fillText(t.toFixed(0), x(t), cssH - 20); }
  ctx.fillText('Seconds after marked liquid application', L + pw / 2, cssH - 5);
  const maxGap = s.max_accepted_gap_s || 2;
  for (const [name, colour, dash] of [['test', '#c2185b', []], ['control', '#1565c0', [2, 3]]]) {
    ctx.strokeStyle = colour; ctx.lineWidth = 1.8; ctx.setLineDash(dash); ctx.beginPath();
    let prev = null;
    for (const r of rows) {
      if (r.t > upTo) break;
      if (!r.ok || !Number.isFinite(r[name])) { prev = null; continue; }
      if (prev && r.t - prev.t <= maxGap) ctx.lineTo(x(r.t), y(r[name])); else ctx.moveTo(x(r.t), y(r[name]));
      prev = r;
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.strokeStyle = '#696969'; ctx.lineWidth = 1;
  for (const r of rows) if (!r.ok && r.t <= upTo) { ctx.beginPath(); ctx.moveTo(x(r.t), cssH - B + 3); ctx.lineTo(x(r.t), cssH - B + 7); ctx.stroke(); }
  if (baseline && Number.isFinite(baseline.endpoint_estimate_test_contrast_dn)) {
    const v = baseline.endpoint_estimate_test_contrast_dn, a = baseline.last_observation_s, b = Math.min(end, policy.endpoint_s ?? end, upTo);
    if (b >= a) { ctx.strokeStyle = '#6b6b6b'; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(x(a), y(v)); ctx.lineTo(x(b), y(v)); ctx.stroke(); ctx.setLineDash([]); }
  }
  if (Number.isFinite(upTo)) {                // Replay: a cursor at the current time
    ctx.strokeStyle = '#262626'; ctx.lineWidth = 1; ctx.beginPath();
    ctx.moveTo(x(Math.min(end, upTo)), T); ctx.lineTo(x(Math.min(end, upTo)), T + ph); ctx.stroke();
    return;
  }
  $('r-chart-note').textContent = 'Actual exported observations. Shaded: early window and endpoint window. Screened-out frames are ticks at the bottom and do not connect the curves.';
}

// Recent recordings (home screen)
async function loadRecent() {
  try {
    const { runs } = await api('/api/m/runs');
    const list = $('recent-list');
    list.replaceChildren();
    for (const r of runs.slice(0, 8)) {
      const li = document.createElement('li');
      li.innerHTML = '<span></span><span></span>';
      const when = r.uploaded_utc ? new Date(r.uploaded_utc).toLocaleString([], { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }) : '';
      li.firstChild.textContent = (r.codes.length ? r.codes.join(' + ') : r.file || 'Recording') + (when ? ' · ' + when : '');
      li.lastChild.textContent = r.analysis.length ? (r.analysis.every(x => x === 'complete') ? 'result' : r.analysis.join(', '))
        : r.preparation === 'ready' ? 'not analysed' : r.preparation;
      li.onclick = () => reopenRun(r.run_id);
      list.append(li);
    }
    $('recent').classList.toggle('hidden', runs.length === 0);
  } catch (_) { /* the connection note already says what is wrong */ }
}

async function reopenRun(runId) {
  const settings = await api('/api/m/runs/' + runId);
  STATE.settings = settings; STATE.runId = runId;
  if (!STATE.marks || STATE.marks.runId !== runId) STATE.marks = loadDraft(runId);
  const latest = (settings.analyses || []).slice(-1)[0];
  if (latest && latest.cassettes.some(c => ['queued', 'running'].includes(c.status))) return watchAnalysis(runId);
  if (latest) return showResult(runId, latest);
  openRun(runId);
}

window.addEventListener('DOMContentLoaded', () => {
  $('preset').onchange = () => { if ($('preset').value !== 'custom') applyPreset($('preset').value); };
  for (const key of SETTING_KEYS) $('set-' + key).addEventListener('input', () => { $('preset').value = 'custom'; $('preset-text').textContent = 'Custom settings.'; updateCoverage(); });
  $('details-run').onclick = startAnalysis;
  $('details-back').onclick = () => show(STATE.marks && STATE.marks.source === 'auto' ? 'auto' : 'apptime');
  $('r-home').onclick = () => { show('home'); loadRecent(); };
  $('r-new').onclick = () => {
    // Analyse the same video again: back to the Mac's boxes.
    window.startAuto(STATE.runId);
  };
  loadRecent();
});
