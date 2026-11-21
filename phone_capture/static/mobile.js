// KinetiFlow phone app. Plain JavaScript, no libraries, works offline.
// The phone only records, uploads and displays; all analysis runs on the Mac.
'use strict';

const $ = id => document.getElementById(id);

// The access token arrives in the link from the QR code (?t=...). The server also stores it in a
// cookie, but sending it as a header too keeps working if a browser drops the cookie.
const TOKEN = new URLSearchParams(location.search).get('t') || '';
const withToken = path => TOKEN ? path + (path.includes('?') ? '&' : '?') + 't=' + encodeURIComponent(TOKEN) : path;

async function api(path, options = {}) {
  const headers = Object.assign({}, options.headers || {});
  if (TOKEN) headers['X-KinetiFlow-Token'] = TOKEN;
  const response = await fetch(path, Object.assign({}, options, { headers, credentials: 'same-origin' }));
  let body = null;
  try { body = await response.json(); } catch (_) { /* not JSON */ }
  if (!response.ok) throw new Error((body && body.error) || `The Mac answered ${response.status}.`);
  return body;
}

function setNote(el, text, state) {
  el.textContent = text;
  el.className = 'card note ' + (state || '');
}

// ------------------------------------------------------------------ what this phone supports
// Checked once at start-up so that unsupported features are never offered (brief section 5).
function detectCapabilities() {
  const md = navigator.mediaDevices;
  const recorder = typeof window.MediaRecorder === 'function';
  const types = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'];
  const supported = recorder && typeof MediaRecorder.isTypeSupported === 'function'
    ? types.filter(t => { try { return MediaRecorder.isTypeSupported(t); } catch (_) { return false; } })
    : [];
  const ios = (navigator.userAgent.match(/OS (\d+)_(\d+)(?:_(\d+))? like Mac OS X/) || []).slice(1).filter(Boolean).join('.');
  return {
    secureContext: window.isSecureContext === true,
    camera: !!(md && typeof md.getUserMedia === 'function'),
    mediaRecorder: recorder,
    recordingTypes: supported,
    wakeLock: 'wakeLock' in navigator,
    standalone: window.matchMedia('(display-mode: standalone)').matches || navigator.standalone === true,
    iosVersion: ios || null,
    userAgent: navigator.userAgent,
  };
}

function showCapabilities(caps) {
  const rows = [
    ['Phone camera app path', true],
    ['Secure connection (HTTPS)', caps.secureContext],
    ['Camera access from the page', caps.camera && caps.secureContext],
    ['In-app recording (MediaRecorder)', caps.mediaRecorder && caps.recordingTypes.length > 0],
    ['Keep screen on (Wake Lock)', caps.wakeLock],
    ['Opened from home screen', caps.standalone],
  ];
  const list = $('capabilities');
  list.replaceChildren();
  for (const [name, ok] of rows) {
    const li = document.createElement('li');
    li.className = ok ? 'yes' : 'no';
    li.innerHTML = '<span></span><span></span>';
    li.firstChild.textContent = name;
    li.lastChild.textContent = ok ? 'yes' : 'no';
    list.append(li);
  }
  const extra = document.createElement('li');
  extra.innerHTML = '<span>Recording formats</span><span></span>';
  extra.lastChild.textContent = caps.recordingTypes.join(', ') || 'none';
  list.append(extra);
  if (caps.iosVersion) {
    const ios = document.createElement('li');
    ios.innerHTML = '<span>iOS version</span><span></span>';
    ios.lastChild.textContent = caps.iosVersion;
    list.append(ios);
  }
}

// ------------------------------------------------------------------ screens
function show(screen) {
  for (const el of document.querySelectorAll('.screen')) el.classList.toggle('hidden', el.id !== 'screen-' + screen);
  document.body.classList.toggle('wide', screen === 'replay');   // Replay uses the width of a Mac screen
  window.scrollTo(0, 0);
}

const STATE = { maxUploadBytes: 4 * 1024 ** 3, chunkBytes: 8 * 1024 * 1024, runId: null, settings: null };
const mb = bytes => (bytes / 1e6).toFixed(bytes < 1e8 ? 1 : 0) + ' MB';

// Keep the screen on during long uploads where the browser allows it (feature check, no fallback needed).
let wakeLock = null;
async function keepAwake(on) {
  try {
    if (on && 'wakeLock' in navigator && !wakeLock) wakeLock = await navigator.wakeLock.request('screen');
    if (!on && wakeLock) { await wakeLock.release(); wakeLock = null; }
  } catch (_) { wakeLock = null; }
}

// ------------------------------------------------------------------ C: native camera / existing video
let currentUpload = null;   // {file, method, cancelled, xhr}

function pickFile(input, method) {
  input.addEventListener('change', () => {
    const file = input.files && input.files[0];
    input.value = '';                    // allow choosing the same file again later
    if (file) uploadFile(file, method);
  });
}

// Upload in chunks (8 MiB), each with its SHA-256, so a dropped connection costs one chunk, and
// choosing the same file again later resumes where it stopped (the Mac recognises the file by
// name, size and the fingerprints of its first and last chunk).
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const clock = s => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`;

function putChunk(uploadId, index, buffer, hash, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    currentUpload.xhr = xhr;
    xhr.open('PUT', `/api/m/uploads/${uploadId}/chunks/${index}`);
    xhr.setRequestHeader('X-Chunk-SHA256', hash);
    if (TOKEN) xhr.setRequestHeader('X-KinetiFlow-Token', TOKEN);
    xhr.upload.onprogress = event => onProgress(event.loaded);
    xhr.onload = () => {
      let body = null;
      try { body = JSON.parse(xhr.responseText); } catch (_) { /* ignore */ }
      if (xhr.status === 200) resolve(body);
      else reject(Object.assign(new Error((body && body.error) || `The Mac answered ${xhr.status}.`), { status: xhr.status }));
    };
    xhr.onerror = () => reject(new Error('connection lost'));
    xhr.onabort = () => reject(Object.assign(new Error('cancelled'), { cancelled: true }));
    xhr.send(buffer);
  });
}

async function readChunk(file, index, chunk) {
  const buffer = await file.slice(index * chunk, Math.min(file.size, (index + 1) * chunk)).arrayBuffer();
  return { index, buffer, hash: await sha256Hex(buffer) };
}

async function uploadFile(file, method) {
  show('upload');
  $('upload-name').textContent = `${file.name || 'Video'} · ${mb(file.size)}`;
  $('upload-error').classList.add('hidden');
  $('upload-retry-row').classList.add('hidden');
  $('upload-cancel').classList.remove('hidden');
  $('upload-progress').value = 0;
  $('upload-awake').classList.toggle('hidden', 'wakeLock' in navigator);
  if (file.size > STATE.maxUploadBytes) {
    return uploadFailed(`This video is ${mb(file.size)}; the Mac accepts at most ${mb(STATE.maxUploadBytes)}.`, false);
  }
  const upload = currentUpload = { file, method, cancelled: false, xhr: null };
  keepAwake(true);
  try {
    $('upload-text').textContent = 'Checking the file…';
    const chunk = STATE.chunkBytes, n = Math.max(1, Math.ceil(file.size / chunk));
    const first = await readChunk(file, 0, chunk);
    const last = n > 1 ? await readChunk(file, n - 1, chunk) : first;
    const session = await api('/api/m/uploads', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: file.name || 'recording', size: file.size, type: file.type, last_modified: file.lastModified,
        method, first_sha256: first.hash, last_sha256: last.hash }) });
    if (session.run_id) {                       // this exact file is already on the Mac
      $('upload-text').textContent = 'This video is already on the Mac; opening it.';
      keepAwake(false);
      return openRun(session.run_id);
    }
    const have = new Set(session.received);
    const todo = [];
    for (let i = 0; i < session.n_chunks; i++) if (!have.has(i)) todo.push(i);
    const size = i => Math.min(chunk, file.size - i * chunk);
    let done = Array.from(have).reduce((sum, i) => sum + size(i), 0);
    const resumed = done > 0;
    const samples = [[Date.now(), done]];            // for the speed over the last ~10 s
    const showProgress = extra => {
      const now = Date.now(), sent = done + extra;
      samples.push([now, sent]);
      while (samples.length > 2 && now - samples[0][0] > 10000) samples.shift();
      const [t0, b0] = samples[0];
      const rate = now > t0 ? (sent - b0) / ((now - t0) / 1000) : 0;
      $('upload-progress').value = sent / file.size;
      $('upload-text').textContent = `${Math.floor(100 * sent / file.size)} % · ${mb(sent)} of ${mb(file.size)}` +
        (rate > 0 ? ` · ${(rate * 8 / 1e6).toFixed(0)} Mbit/s · about ${clock((file.size - sent) / rate)} left` : '') +
        (resumed ? ' · resumed' : '');
    };
    showProgress(0);
    let next = todo.length ? readChunk(file, todo[0], chunk) : null;
    for (let k = 0; k < todo.length; k++) {
      const piece = await next;
      next = k + 1 < todo.length ? readChunk(file, todo[k + 1], chunk) : null;   // read the next one meanwhile
      for (let attempt = 0; ; attempt++) {
        if (upload.cancelled) throw Object.assign(new Error('cancelled'), { cancelled: true });
        try {
          await putChunk(session.upload_id, piece.index, piece.buffer, piece.hash, sent => showProgress(sent));
          break;
        } catch (error) {
          if (error.cancelled) throw error;
          if (error.status === 403 || attempt >= 6) throw error;
          const wait = [1, 2, 4, 8, 15, 30][attempt];
          $('upload-text').textContent = `Connection problem (${error.message}). Trying chunk ${piece.index + 1} again in ${wait} s…`;
          await sleep(wait * 1000);
        }
      }
      done += piece.buffer.byteLength;
      showProgress(0);
    }
    $('upload-text').textContent = 'All chunks arrived. The Mac is checking the whole file…';
    const result = await api(`/api/m/uploads/${session.upload_id}/finish`, { method: 'POST' });
    keepAwake(false);
    $('upload-text').textContent = 'Upload complete.';
    openRun(result.run_id);
  } catch (error) {
    keepAwake(false);
    if (error.cancelled) return show('home');
    uploadFailed(`Upload paused: ${error.message} Tap Resume (or choose the same video again later): ` +
      'the chunks already on the Mac are kept.', true);
  }
}

function uploadFailed(message, canRetry) {
  $('upload-cancel').classList.add('hidden');
  setNote($('upload-error'), message, 'bad');
  $('upload-retry-row').classList.remove('hidden');
  $('upload-retry').classList.toggle('hidden', !canRetry);
}

// After the upload the Mac checks the video and, if needed, repackages a copy; then (app-auto) it
// finds the cassettes, their boxes and start times. Poll until both are done.
async function openRun(runId) {
  STATE.runId = runId;
  try { localStorage.setItem('kf_last_run', runId); } catch (_) { /* private mode */ }
  show('prepared');
  setNote($('prep-status'), 'Checking the video on the Mac…', '');
  $('prep-details').classList.add('hidden');
  $('prep-next').classList.add('hidden');
  for (;;) {
    let settings;
    try {
      settings = await api('/api/m/runs/' + runId);
    } catch (error) {
      setNote($('prep-status'), 'Cannot read the run from the Mac: ' + error.message, 'bad');
      return;
    }
    if (settings.preparation.status !== 'preparing') {
      showPrepared(settings);
      if ((settings.auto_regions || {}).status !== 'detecting') return;
    }
    await new Promise(resolve => setTimeout(resolve, settings.preparation.status === 'preparing' ? 1000 : 2000));
  }
}

function fact(list, name, value) {
  const li = document.createElement('li');
  li.innerHTML = '<span></span><span></span>';
  li.firstChild.textContent = name;
  li.lastChild.textContent = value;
  list.append(li);
}

function showPrepared(settings) {
  STATE.settings = settings;
  const prep = settings.preparation;
  const ok = prep.status === 'ready';
  setNote($('prep-status'), prep.message, ok ? (prep.transcoded ? 'warn' : 'ok') : 'bad');
  const facts = $('prep-facts');
  facts.replaceChildren();
  const v = settings.prepared_video || settings.original_video || {};
  const o = settings.original;
  if (v.width) fact(facts, 'Frame size', `${v.width} × ${v.height}`);
  if (v.codec) fact(facts, 'Video format', v.codec);
  if (v.fps_nominal) fact(facts, 'Frame rate', `${Number(v.fps_nominal).toFixed(1)} fps`);
  if (o.duration_s) fact(facts, 'Length', `${Math.floor(o.duration_s / 60)} min ${Math.round(o.duration_s % 60)} s`);
  if (v.bitrate_mbit_s) fact(facts, 'Bitrate', `${Number(v.bitrate_mbit_s).toFixed(1)} Mbit/s`);
  fact(facts, 'Size', mb(o.bytes));
  fact(facts, 'Fingerprint (SHA-256)', o.sha256.slice(0, 12) + '…');
  fact(facts, 'Original on the Mac', 'kept, read-only');
  const check = settings.recompression;
  $('prep-recompressed').classList.toggle('hidden', !(check && check.warning));
  if (check && check.warning) setNote($('prep-recompressed'), `${check.message} (${check.reasons.join('; ')}).`, 'warn');
  const steps = $('prep-steps');
  steps.replaceChildren(...(prep.steps || []).map(text => { const li = document.createElement('li'); li.textContent = text; return li; }));
  $('prep-details').classList.remove('hidden');
  // app-auto: the button appears once the Mac has looked for the cassettes (found or not).
  const auto = settings.auto_regions || {};
  const note = $('prep-auto');
  note.classList.toggle('hidden', !ok || !auto.status);
  if (auto.status === 'detecting') {
    const since = auto.started_utc ? Math.max(0, Math.round((Date.now() - Date.parse(auto.started_utc)) / 1000)) : 0;
    setNote(note, `Finding the cassettes, their boxes and start times on the Mac… (${since} s; about 1½ minutes ` +
      'for a 20-minute video)', '');
  } else if (auto.status) {
    setNote(note, auto.message || '', auto.status === 'done' && !auto.hand_regions && !(auto.hand_start || []).length ? 'ok' : 'warn');
  }
  $('prep-next').classList.toggle('hidden', !(ok && ['done', 'failed'].includes(auto.status) && typeof window.startAuto === 'function'));
}

// ------------------------------------------------------------------ start-up
const CAPS = detectCapabilities();

async function start() {
  showCapabilities(CAPS);
  $('ca-link').href = withToken('/ca');
  pickFile($('pick-camera'), 'phone_camera_app');
  pickFile($('pick-existing'), 'existing_video');
  $('upload-cancel').onclick = () => { if (currentUpload) { currentUpload.cancelled = true; if (currentUpload.xhr) currentUpload.xhr.abort(); } };
  $('upload-retry').onclick = () => currentUpload && uploadFile(currentUpload.file, currentUpload.method);
  $('upload-back').onclick = () => show('home');
  $('prep-home').onclick = () => show('home');
  $('prep-next').onclick = () => window.startAuto && window.startAuto(STATE.runId);
  try {
    const info = await api('/api/ping');
    STATE.maxUploadBytes = info.max_upload_bytes || STATE.maxUploadBytes;
    STATE.chunkBytes = info.upload_chunk_bytes || STATE.chunkBytes;
    // Plain HTTP is a supported mode: the phone camera app path needs nothing more.
    const how = info.https ? 'over HTTPS' : 'over plain HTTP. The phone camera app path works fully';
    setNote($('connection'), `Connected to the Mac ${how}.`, 'ok');
    $('cert-card').classList.toggle('hidden', !info.certificate_available);
  } catch (error) {
    setNote($('connection'), 'Cannot reach the Mac: ' + error.message +
      ' Check that the phone and Mac are on the same Wi-Fi and the server is running.', 'bad');
  }
}

// All scripts (mobile.js, regions.js, …) have loaded by DOMContentLoaded.
window.addEventListener('DOMContentLoaded', start);
