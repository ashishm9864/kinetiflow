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

// ------------------------------------------------------------------ start-up
const CAPS = detectCapabilities();

async function start() {
  showCapabilities(CAPS);
  $('ca-link').href = withToken('/ca');
  try {
    const info = await api('/api/ping');
    const how = info.https ? 'over HTTPS' : 'over plain HTTP (use the phone camera app; in-app recording needs HTTPS)';
    setNote($('connection'), `Connected to the Mac ${how}.`, info.https ? 'ok' : 'warn');
  } catch (error) {
    setNote($('connection'), 'Cannot reach the Mac: ' + error.message +
      ' Check that the phone and Mac are on the same Wi-Fi and the server is running.', 'bad');
  }
}

start();
