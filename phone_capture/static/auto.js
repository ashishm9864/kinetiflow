// KinetiFlow phone app, automatic boxes: the Mac finds the cassettes, their four boxes and start times
// (phone_capture/auto_detect.py, the automatic batch detector); the phone shows them with an OK
// button. The hand-drawing screens of regions.js are the main path when the detector is not sure
// (or only the start time, when none was found); when it is sure they are one tap away under
// "Boxes wrong? Draw by hand". After OK the analysis is the same as before.
'use strict';

function autoVideoSize() {
  const v = (STATE.settings && (STATE.settings.prepared_video || STATE.settings.original_video)) || {};
  return [Number(v.width) || 0, Number(v.height) || 0];
}

// STATE.marks from the proposal, in the same form as boxes and times marked by hand.
function marksFromProposal(runId, auto) {
  const marks = blankMarks(runId);
  [marks.width, marks.height] = autoVideoSize();
  marks.source = 'auto';
  marks.detection = auto.detect_id || null;
  marks.how = {};
  for (const c of auto.cassettes || []) {
    if (!(c.position in marks.regions)) continue;
    if (c.rois) marks.regions[c.position] = { ...c.rois };
    marks.appTime[c.position] = c.reaction_start_s;
    marks.how[c.position] = c.start_method ? 'found from ' + c.start_method : 'found by the Mac';
  }
  return marks;
}

const autoPicture = (runId, auto, name) => withToken(`/api/m/runs/${runId}/auto/${auto.detect_id}/${name}`);

function autoCassetteCard(runId, auto, c) {
  const card = document.createElement('div');
  card.className = 'card stack auto-cassette';
  const title = document.createElement('h2');
  title.textContent = `Cassette ${c.position}`;
  card.append(title);
  if (c.picture) {
    const img = document.createElement('img');
    img.className = 'frame-img';
    img.alt = `Cassette ${c.position} with its boxes, about one minute after the start and at the end of the video`;
    img.src = autoPicture(runId, auto, c.picture);
    const caption = document.createElement('p');
    caption.className = 'small';
    const [early, late] = c.picture_times_s || [];
    caption.textContent = `Left: ${Math.round(early)} s into the video` +
      (c.reaction_start_s == null ? '' : ' (about 1 minute after the start)') + `. Right: ${Math.round(late)} s, the end of the video. ` +
      'Top: the whole cassette. Bottom: enlarged on the test, control and background boxes.';
    card.append(img, caption);
  }
  const facts = document.createElement('ul');
  facts.className = 'checks';
  fact(facts, 'Start (liquid reaches the sample well)', c.reaction_start_s == null ? 'not found: set it by hand'
    : `${timeText(c.reaction_start_s)} into the video`);
  if (c.reaction_start_s != null && c.start_method) fact(facts, 'Found from', c.start_method);
  fact(facts, 'Detector confidence', c.region_confidence == null ? '–' : Number(c.region_confidence).toFixed(2));
  card.append(facts);
  const notes = (c.hand_reasons || []).map(text => 'Not sure: ' + text).concat(c.notes || []);
  if (notes.length) {
    const list = document.createElement('ul');
    list.className = 'warnings';
    for (const text of notes) { const li = document.createElement('li'); li.textContent = text; list.append(li); }
    card.append(list);
  }
  return card;
}

function renderAuto(runId, auto) {
  const hand = !!auto.hand_regions, startHand = (auto.hand_start || []).length > 0;
  setNote($('auto-status'), auto.message || '', hand || startHand ? 'warn' : 'ok');
  const overview = $('auto-overview');
  overview.classList.toggle('hidden', !auto.overview_picture);
  if (auto.overview_picture) overview.src = autoPicture(runId, auto, auto.overview_picture);
  $('auto-cassettes').replaceChildren(...(auto.cassettes || []).map(c => autoCassetteCard(runId, auto, c)));
  $('auto-ok').classList.toggle('hidden', hand || startHand);
  $('auto-hand').classList.toggle('hidden', !hand);
  $('auto-start-hand').classList.toggle('hidden', hand || !startHand);
  // Always there when the detector was sure: the person checking the pictures has the last word.
  $('auto-override').classList.toggle('hidden', hand);
}

window.startAuto = async function (runId) {
  try { STATE.settings = await api('/api/m/runs/' + runId); } catch (_) { /* keep what we have */ }
  const auto = STATE.settings && STATE.settings.auto_regions;
  if (!auto || auto.status === 'detecting') return openRun(runId);   // still working: the waiting screen
  STATE.runId = runId;
  STATE.marks = marksFromProposal(runId, auto);
  show('auto');
  renderAuto(runId, auto);
};

window.addEventListener('DOMContentLoaded', () => {
  $('auto-ok').onclick = () => { STATE.marks.source = 'auto'; saveDraft(); window.startDetails(); };
  // Only offered when the detector is not sure: the boxes it did place are the starting point.
  $('auto-hand').onclick = () => { STATE.marks.source = 'hand'; window.startRegions(STATE.marks.runId); };
  $('auto-start-hand').onclick = () => { STATE.marks.source = 'auto-start'; startAppTime(); };
  // The detector was sure but the boxes look wrong: hand drawing, starting from its boxes and start.
  $('auto-override').onclick = () => { STATE.marks.source = 'hand'; window.startRegions(STATE.marks.runId); };
  $('auto-back').onclick = () => show('prepared');
});
