const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const read = name => fs.readFileSync(path.join(__dirname, '../src/dinov3_cases/dinov3_cases/api', name), 'utf8');
const html = read('templates/cases.html');

async function page(detections = []) {
  function element() {
    return {
      value: '', textContent: '', children: [], dataset: {}, style: {},
      append(...children) { this.children.push(...children); },
      replaceChildren(...children) { this.children = children; },
    };
  }
  const elements = new Map([...html.matchAll(/id="([^"]+)"/g)].map(m => [m[1], element()]));
  const el = id => elements.get(id);
  const state = {
    cases: ['apple'], selected: 'apple', status: 'SAM3 → DINOv3', camera_connected: true,
    source: 'camera', overlay_ready: true, camera_topic: '/camera/image', camera_fps: 30,
    tracker_backend: 'nvdcf', model_id: 'DINOv3', grounding_model_id: 'SAM3',
  };
  const context = vm.createContext({
    document: {getElementById: el, createElement: element},
    Option: function(text, value) { return {text, value}; },
    setInterval() {}, setTimeout() {}, sam3Region: {update() {}}, sam3Intervals: {update() {}},
    fetch: async url => ({
      ok: true, json: async () => url === '/api/status' ? state : url === '/api/detections' ?
        {detections} : {images: [{name: 'photo.png', original_size: [50, 50], size: [384, 384]}]},
    }),
  });
  vm.runInContext(read('static/ui_messages.js'), context);
  vm.runInContext(read('static/cases.js'), context);
  await new Promise(resolve => setImmediate(resolve));
  return {el, state, context};
}

function text(node) {
  return typeof node === 'string' ? node : [node.textContent, ...node.children.map(text)].join(' ');
}

test('live results explain known, unknown, pending and empty library matches', async () => {
  const {el} = await page([
    {label: 'apple', detection_label: 'fruit', detection_score: 0.95, score: 0.892,
      track_status: 'confirmed', reason: 'matched', margin: 0.1},
    {label: 'unknown', reason: 'low_similarity', candidate: 'pear', score: 0},
    {label: 'unknown', reason: 'recognition_pending'},
    {label: 'unknown', reason: 'empty_gallery'},
  ]);
  const results = el('recognition-list').children.map(text);
  assert.match(results[0], /apple.*Detection Score 0.95.*Image Similarity 0.892.*Tracking/);
  assert.match(results[1], /Unknown Object.*0.000.*Insufficient similarity.*Closest Match · pear/);
  assert.match(results[2], /Checking match/);
  assert.match(results[3], /Add reference images/);
  assert.doesNotMatch(results.join(' '), /DINO|Lab gap|low_similarity|confirmed/);
  assert.match(text(el('detection-details')), /DINO.*Lab gap.*confirmed/);
});

test('recognition status and errors keep technical information in the system panel', async () => {
  const {el, state, context} = await page();
  assert.equal(el('status').textContent, 'Recognition active');
  assert.equal(el('camera-status').textContent, 'Camera connected');
  assert.match(el('system-camera').textContent, /camera.*FPS/);
  assert.match(el('system-status').textContent, /SAM3.*DINOv3/);
  state.status = 'Loading DINOv3 model…';
  await context.refresh();
  assert.equal(el('status').textContent, 'Starting recognition…');
  state.status = 'Model load failed: SAM3';
  await context.refresh();
  assert.match(el('status').textContent, /Recognition failed/);
  assert.match(el('system-status').textContent, /SAM3/);
  assert.match(context.userMessage('SAM3 requires one to four comma-separated class names'), /1–4 object names/);
  assert.doesNotMatch(context.userMessage('SAM3 is loading.'), /SAM3/);
  Object.assign(state, {source: 'upload', camera_connected: false, status: 'ready'});
  await context.refresh();
  assert.equal(el('live-title').textContent, 'Uploaded Image');
  assert.equal(el('status').textContent, 'Image processed');
});

test('reference previews use the original image until patch grids are enabled', async () => {
  const {el, context} = await page();
  const preview = () => el('reference-gallery').children[0].children[0];
  assert.match(preview().src, /images\/file\/apple\/photo.png/);
  el('reference-grid').checked = true;
  await context.refreshReferences('apple', 1, 16);
  assert.match(preview().src, /references\/grid\/apple\/photo.png/);
});
