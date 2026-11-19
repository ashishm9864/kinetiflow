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
  window.scrollTo(0, 0);
}

const STATE = { maxUploadBytes: 4 * 1024 ** 3, runId: null, settings: null };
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
let currentUpload = null;   // {file, method, xhr}

function pickFile(input, method) {
  input.addEventListener('change', () => {
    const file = input.files && input.files[0];
    input.value = '';                    // allow choosing the same file again later
    if (file) uploadFile(file, method);
  });
}

function uploadFile(file, method) {
  show('upload');
  $('upload-name').textContent = `${file.name || 'Video'} · ${mb(file.size)}`;
  $('upload-error').classList.add('hidden');
  $('upload-retry-row').classList.add('hidden');
  $('upload-cancel').classList.remove('hidden');
  $('upload-progress').value = 0;
  if (file.size > STATE.maxUploadBytes) {
    return uploadFailed(`This video is ${mb(file.size)}; the Mac accepts at most ${mb(STATE.maxUploadBytes)}.`, false);
  }
  const xhr = new XMLHttpRequest();
  currentUpload = { file, method, xhr };
  const started = Date.now();
  xhr.open('POST', '/api/m/upload');
  xhr.setRequestHeader('X-Filename', encodeURIComponent(file.name || 'recording'));
  xhr.setRequestHeader('X-Recording-Method', method);
  if (TOKEN) xhr.setRequestHeader('X-KinetiFlow-Token', TOKEN);
  xhr.upload.onprogress = event => {
    if (!event.lengthComputable) return;
    const fraction = event.loaded / event.total;
    const seconds = (Date.now() - started) / 1000;
    const rate = event.loaded / Math.max(seconds, 0.5);
    const left = rate > 0 ? Math.round((event.total - event.loaded) / rate) : 0;
    $('upload-progress').value = fraction;
    $('upload-text').textContent = `${Math.round(fraction * 100)} % · ${mb(event.loaded)} of ${mb(event.total)} · ` +
      `${(rate * 8 / 1e6).toFixed(0)} Mbit/s · about ${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')} left`;
  };
  xhr.onload = () => {
    keepAwake(false);
    let body = null;
    try { body = JSON.parse(xhr.responseText); } catch (_) { /* ignore */ }
    if (xhr.status === 200 && body && body.run_id) {
      $('upload-text').textContent = 'Upload complete.';
      openRun(body.run_id);
    } else {
      uploadFailed((body && body.error) || `The Mac answered ${xhr.status}.`, true);
    }
  };
  xhr.onerror = () => { keepAwake(false); uploadFailed('The upload was interrupted (Wi-Fi or screen lock).', true); };
  xhr.onabort = () => { keepAwake(false); show('home'); };
  keepAwake(true);
  $('upload-text').textContent = 'Starting…';
  xhr.send(file);
}

function uploadFailed(message, canRetry) {
  $('upload-cancel').classList.add('hidden');
  setNote($('upload-error'), message, 'bad');
  $('upload-retry-row').classList.remove('hidden');
  $('upload-retry').classList.toggle('hidden', !canRetry);
}

// After the upload the Mac checks the video and, if needed, repackages a copy. Poll until done.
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
    if (settings.preparation.status !== 'preparing') return showPrepared(settings);
    await new Promise(resolve => setTimeout(resolve, 1000));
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
  const steps = $('prep-steps');
  steps.replaceChildren(...(prep.steps || []).map(text => { const li = document.createElement('li'); li.textContent = text; return li; }));
  $('prep-details').classList.remove('hidden');
  // Feature D adds the region screen; the button appears once it exists.
  $('prep-next').classList.toggle('hidden', !(ok && typeof window.startRegions === 'function'));
}

// ------------------------------------------------------------------ start-up
const CAPS = detectCapabilities();

async function start() {
  showCapabilities(CAPS);
  $('ca-link').href = withToken('/ca');
  pickFile($('pick-camera'), 'phone_camera_app');
  pickFile($('pick-existing'), 'existing_video');
  $('upload-cancel').onclick = () => currentUpload && currentUpload.xhr.abort();
  $('upload-retry').onclick = () => currentUpload && uploadFile(currentUpload.file, currentUpload.method);
  $('upload-back').onclick = () => show('home');
  $('prep-home').onclick = () => show('home');
  $('prep-next').onclick = () => window.startRegions && window.startRegions(STATE.runId);
  try {
    const info = await api('/api/ping');
    STATE.maxUploadBytes = info.max_upload_bytes || STATE.maxUploadBytes;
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
