// KinetiFlow phone app, feature F: Replay. The saved contrast curve builds up at about 30× speed
// beside the matching video frames. Saved outputs only (summary.json, trace.csv and the original
// video); nothing is analysed again.
'use strict';

const replay = { data: null, frames: [], playing: false, t: 0, speed: 30, last: 0, crop: null, runId: '', jobId: '' };

// Around the test, control and background regions, with margins (the cassette window).
function replayCrop(rois, size) {
  const rects = ['test', 'control', 'background'].map(n => rois[n]).filter(Boolean);
  if (!rects.length || !size) return null;
  const x0 = Math.min(...rects.map(r => r[0])), y0 = Math.min(...rects.map(r => r[1]));
  const x1 = Math.max(...rects.map(r => r[0] + r[2])), y1 = Math.max(...rects.map(r => r[1] + r[3]));
  const h = Math.max(60, (y1 - y0) * 2.2), w = Math.max(x1 - x0 + 80, h * 0.75);
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const x = Math.max(0, Math.min(size[0] - w, cx - w / 2)), y = Math.max(0, Math.min(size[1] - h, cy - h / 2));
  return [Math.round(x), Math.round(y), Math.round(Math.min(w, size[0])), Math.round(Math.min(h, size[1]))];
}

async function openReplay(runId, jobId) {
  show('replay');
  replay.playing = false; replay.runId = runId; replay.jobId = jobId; replay.frames = [];
  $('replay-play').textContent = 'Play';
  $('replay-status').textContent = 'Loading the saved result…';
  try { replay.data = await api(`/api/m/runs/${runId}/result/${jobId}`); } catch (error) {
    $('replay-status').textContent = 'Could not load the saved result: ' + error.message; return;
  }
  const s = replay.data.summary, meta = (s.provenance || {}).metadata || {};
  $('replay-title').textContent = [meta.run_id, meta.assay].filter(Boolean).join(' · ') || 'Saved result';
  const times = replay.data.trace.t_seconds.filter(Number.isFinite);
  replay.start = Math.min(...times); replay.end = Math.max(...times); replay.t = replay.start;
  $('replay-slider').min = replay.start; $('replay-slider').max = replay.end; $('replay-slider').value = replay.start;
  replay.crop = replayCrop((s.provenance || {}).rois_xywh || {}, replay.data.frame_size);
  drawReplay();
  if (!replay.data.video_available) {
    $('replay-frame-box').classList.add('hidden');
    $('replay-status').textContent = 'The video of this run is no longer on the Mac: the curve alone is replayed.';
    return;
  }
  $('replay-frame-box').classList.remove('hidden');
  await loadReplayFrames();
}

// About 120 frames spread over the trace, cropped to the cassette, fetched four at a time.
async function loadReplayFrames() {
  const tr = replay.data.trace, n = tr.t_seconds.length;
  const step = Math.max(1, Math.ceil(n / 120));
  const wanted = [];
  for (let i = 0; i < n; i += step) if (Number.isFinite(tr.video_time_s[i])) wanted.push({ t: tr.t_seconds[i], video: tr.video_time_s[i] });
  const job = replay.jobId, run = replay.runId;
  let loaded = 0, next = 0;
  const worker = async () => {
    while (next < wanted.length && replay.jobId === job) {
      const item = wanted[next++];
      const params = { t: item.video.toFixed(3), w: 480, q: 72, job };
      if (replay.crop) params.crop = replay.crop.join(',');
      try { item.img = (await fetchFrame(run, params)).img; } catch (_) { /* skip this frame */ }
      loaded++;
      if (replay.jobId === job) {
        replay.frames = wanted.filter(f => f.img);
        $('replay-status').textContent = loaded < wanted.length ? `Loading video frames ${loaded} / ${wanted.length}…` : 'Ready. Tap Play.';
        if (!replay.playing) drawReplay();
      }
    }
  };
  await Promise.all([worker(), worker(), worker(), worker()]);
}

function drawReplay() {
  const d = replay.data;
  if (!d) return;
  drawChart($('replay-chart'), d.trace, d.summary, { upTo: replay.t });
  const time = replay.t;
  $('replay-time').textContent = `${minutes(Math.abs(time))} ${time < 0 ? 'before' : 'after'} application · ${replay.speed}×`;
  $('replay-slider').value = time;
  const frame = replay.frames.filter(f => f.t <= time + 1e-6).pop() || replay.frames[0];
  const canvas = $('replay-frame');
  if (!frame || !frame.img) return;
  const box = canvas.parentElement.clientWidth || 300;
  const ratio = frame.img.naturalHeight / frame.img.naturalWidth;
  // Short enough on a phone that the frame and the curve fit on one screen; larger on a Mac.
  const maxH = window.innerWidth >= 900 ? 460 : Math.max(200, Math.min(300, window.innerHeight * 0.32));
  const cssW = Math.min(box, maxH / ratio), dpr = Math.min(3, window.devicePixelRatio || 1);
  canvas.style.width = cssW + 'px'; canvas.style.height = cssW * ratio + 'px';
  canvas.width = Math.round(cssW * dpr); canvas.height = Math.round(cssW * ratio * dpr);
  const ctx = canvas.getContext('2d');
  ctx.drawImage(frame.img, 0, 0, canvas.width, canvas.height);
  // The regions, as the analysis used them.
  const rois = (d.summary.provenance || {}).rois_xywh || {}, crop = replay.crop || [0, 0, ...(d.frame_size || [1, 1])];
  const k = canvas.width / crop[2];
  for (const name of Object.keys(rois)) {
    const [x, y, w, h] = rois[name];
    ctx.strokeStyle = REGION_COLOUR[name] || '#fff'; ctx.lineWidth = 1.5 * dpr;
    ctx.setLineDash((REGION_DASH[name] || []).map(v => v * dpr));
    ctx.strokeRect((x - crop[0]) * k, (y - crop[1]) * k, w * k, h * k);
  }
  ctx.setLineDash([]);
}

function tick(now) {
  if (!replay.playing) return;
  const dt = (now - replay.last) / 1000;
  replay.last = now;
  replay.t = Math.min(replay.end, replay.t + dt * replay.speed);
  drawReplay();
  if (replay.t >= replay.end) { replay.playing = false; $('replay-play').textContent = 'Play again'; return; }
  requestAnimationFrame(tick);
}

function togglePlay() {
  if (!replay.data) return;
  if (replay.playing) { replay.playing = false; $('replay-play').textContent = 'Play'; return; }
  if (replay.t >= replay.end) replay.t = replay.start;
  replay.playing = true; replay.last = performance.now();
  $('replay-play').textContent = 'Pause';
  requestAnimationFrame(tick);
}

async function loadSaved() {
  try {
    const { analyses } = await api('/api/m/saved');
    const list = $('saved-list');
    list.replaceChildren();
    for (const a of analyses) {
      const li = document.createElement('li');
      li.innerHTML = '<span></span><span></span>';
      const when = a.analysis_utc ? new Date(a.analysis_utc).toLocaleDateString([], { day: 'numeric', month: 'short' }) : '';
      li.firstChild.textContent = `${a.run_code || 'run'}${when ? ' · ' + when : ''}`;
      li.lastChild.textContent = a.has_video ? 'video + curve' : 'curve only';
      li.onclick = () => openReplay(a.run_id, a.job_id);
      list.append(li);
    }
    $('saved').classList.toggle('hidden', analyses.length === 0);
  } catch (_) { /* shown elsewhere */ }
}

window.addEventListener('DOMContentLoaded', () => {
  $('replay-play').onclick = togglePlay;
  $('replay-speed').onchange = () => { replay.speed = Number($('replay-speed').value); drawReplay(); };
  $('replay-slider').oninput = () => { replay.t = Number($('replay-slider').value); drawReplay(); };
  $('replay-back').onclick = () => { replay.playing = false; replay.jobId = ''; show('home'); };
  $('r-replay').onclick = () => {
    const c = resultEntry && resultEntry.cassettes.find(x => x.position === resultPos);
    if (c && c.job_id) openReplay(STATE.runId, c.job_id);
  };
  window.addEventListener('resize', drawReplay);
  loadSaved();
  // server.py --demo opens /m#replay=<run>/<job>
  const match = location.hash.match(/^#replay=([0-9a-f]{32})\/([0-9a-f]{32})$/);
  if (match) openReplay(match[1], match[2]);
});
