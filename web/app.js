import { Booster, margin, predictTree, shap, sigmoid } from './src/boost.js';

const $ = (id) => document.getElementById(id);
const COLORS = ['#2f6fb0', '#e07b1f'];
const rec = await (await fetch('src/recorded.json')).json();

const state = {
  points: [],
  base: 0,
  trees: [],
  booster: null,     // set when training in the browser
  replay: null,      // recorded preset while replaying the native model
  shown: 0,          // rounds shown
  selected: null,    // [x, y] for the SHAP waterfall
  mode: 'explain',
};

function params() {
  return { max_depth: +$('depth').value, eta: +$('eta').value, lambda: +$('lambda').value, gamma: 0, min_child_weight: 1 };
}

function matchesRecording() {
  const p = params();
  return p.max_depth === rec.params.max_depth && p.eta === rec.params.eta && p.lambda === rec.params.lambda;
}

function loadPreset(name) {
  const pr = rec.presets.find((p) => p.name === name);
  state.points = pr ? pr.points.map((p) => p.slice()) : [];
  state.replay = pr && matchesRecording() ? pr : null;
  resetModel();
}

function resetModel() {
  state.booster = null;
  state.trees = [];
  state.shown = 0;
  if (state.replay) {
    state.base = state.replay.base;
  } else {
    state.booster = new Booster(state.points, params());
    state.base = state.booster.base;
  }
  render();
}

function addRounds(k) {
  if (!state.points.length) return;
  for (let i = 0; i < k; i++) {
    if (state.replay && state.shown < state.replay.trees.length) {
      state.trees.push(state.replay.trees[state.shown]);
    } else {
      if (!state.booster) {  // past the end of the recording: continue in the browser
        state.booster = new Booster(state.points, params());
        for (const t of state.trees) {
          state.booster.trees.push(t);
          state.booster.margin = state.booster.margin.map((m, j) => m + predictTree(t, state.points[j][0], state.points[j][1]));
        }
        state.replay = null;
      }
      state.trees.push(state.booster.step());
    }
    state.shown++;
  }
  $('treeIdx').max = String(state.shown);
  $('treeIdx').value = String(state.shown);
  render();
}

// ---- drawing ----

function fitCanvas(c, aspect) {
  const w = Math.max(200, Math.round(c.clientWidth || c.parentElement.clientWidth));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  c.width = Math.round(w * dpr);
  c.height = Math.round(w * aspect * dpr);
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h: w * aspect };
}

function mix(a, b, t) {
  const pa = [1, 3, 5].map((i) => parseInt(a.slice(i, i + 2), 16));
  const pb = [1, 3, 5].map((i) => parseInt(b.slice(i, i + 2), 16));
  return pa.map((v, i) => Math.round(v + (pb[i] - v) * t));
}

function drawSurface() {
  const { ctx, w, h } = fitCanvas($('surface'), 1);
  const N = 72;
  const img = ctx.createImageData(N, N);
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      const x = (i + 0.5) / N, y = 1 - (j + 0.5) / N;
      const p = sigmoid(margin(state.base, state.trees, x, y));
      const c = mix('#d7e6f5', '#f8dcc0', p);
      const k = 4 * (j * N + i);
      img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
    }
  }
  const off = new OffscreenCanvas(N, N);
  off.getContext('2d').putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, w, h);
  // the 0.5 contour as small marks
  ctx.fillStyle = 'rgba(40,40,40,0.55)';
  const M = 120;
  for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
    const x = (i + 0.5) / M, y = 1 - (j + 0.5) / M;
    const a = margin(state.base, state.trees, x, y) > 0;
    const b = margin(state.base, state.trees, x + 1 / M, y) > 0;
    const c = margin(state.base, state.trees, x, y - 1 / M) > 0;
    if (a !== b || a !== c) ctx.fillRect(((i + 1) / M) * w - 0.75, ((j + 1) / M) * h - 0.75, 1.5, 1.5);
  }
  for (const [x, y, c] of state.points) {
    ctx.beginPath();
    ctx.arc(x * w, (1 - y) * h, 4, 0, 2 * Math.PI);
    ctx.fillStyle = COLORS[c];
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#fff';
    ctx.stroke();
  }
  if (state.selected) {
    const [x, y] = state.selected;
    ctx.beginPath();
    ctx.arc(x * w, (1 - y) * h, 9, 0, 2 * Math.PI);
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = '#1d1f1a';
    ctx.stroke();
  }
}

function drawTree() {
  const { ctx, w, h } = fitCanvas($('tree'), 0.6);
  ctx.clearRect(0, 0, w, h);
  const idx = Math.min(+$('treeIdx').value, state.trees.length) - 1;
  $('treeOut').textContent = state.trees.length ? `${idx + 1} of ${state.trees.length}` : 'none yet';
  ctx.font = `${w < 400 ? 10 : 12}px Verdana, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  if (idx < 0) {
    ctx.fillStyle = '#555b4d';
    ctx.fillText('Add a round to grow the first tree.', w / 2, h / 2);
    return;
  }
  const tree = state.trees[idx];
  // In-order positions for leaves, depth for rows.
  const pos = new Map();
  let leafX = 0, maxD = 0;
  const walk = (i, d) => {
    maxD = Math.max(maxD, d);
    const n = tree[i];
    if (n[0] < 0) { pos.set(i, { x: leafX++, d }); return; }
    walk(n[0], d + 1); walk(n[1], d + 1);
    pos.set(i, { x: (pos.get(n[0]).x + pos.get(n[1]).x) / 2, d });
  };
  walk(0, 0);
  const px = (p) => ((p.x + 0.5) / leafX) * w;
  const py = (p) => 16 + (p.d / Math.max(1, maxD)) * (h - 34);
  ctx.strokeStyle = '#9b9584';
  ctx.lineWidth = 1;
  tree.forEach((n, i) => {
    if (n[0] < 0) return;
    for (const c of [n[0], n[1]]) {
      ctx.beginPath(); ctx.moveTo(px(pos.get(i)), py(pos.get(i))); ctx.lineTo(px(pos.get(c)), py(pos.get(c))); ctx.stroke();
    }
  });
  tree.forEach((n, i) => {
    const p = pos.get(i);
    const label = n[0] < 0 ? (n[4] >= 0 ? '+' : '') + n[4].toFixed(2) : `${n[2] ? 'y' : 'x'} < ${n[3].toFixed(2)}`;
    const tw = ctx.measureText(label).width + 8;
    ctx.fillStyle = n[0] < 0 ? (n[4] >= 0 ? '#f8dcc0' : '#d7e6f5') : '#fff';
    ctx.strokeStyle = '#6d6858';
    ctx.beginPath();
    ctx.roundRect(px(p) - tw / 2, py(p) - 10, tw, 20, 4);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#23261f';
    ctx.fillText(label, px(p), py(p));
  });
}

function drawShap() {
  const { ctx, w, h } = fitCanvas($('shap'), 0.4);
  ctx.clearRect(0, 0, w, h);
  ctx.font = `${w < 400 ? 10 : 12}px Verdana, sans-serif`;
  ctx.textBaseline = 'middle';
  if (!state.selected) {
    ctx.fillStyle = '#555b4d';
    ctx.textAlign = 'center';
    ctx.fillText('Choose Explain and click the surface.', w / 2, h / 2);
    return;
  }
  const [x, y] = state.selected;
  const s = shap(state.base, state.trees, x, y);
  const rows = [
    ['expected', 0, s.bias, '#8c8775'],
    ['x = ' + x.toFixed(2), s.bias, s.bias + s.phi[0], s.phi[0] >= 0 ? COLORS[1] : COLORS[0]],
    ['y = ' + y.toFixed(2), s.bias + s.phi[0], s.margin, s.phi[1] >= 0 ? COLORS[1] : COLORS[0]],
    ['f(x, y)', 0, s.margin, '#3b3a33'],
  ];
  const vals = rows.flatMap((r) => [r[1], r[2]]);
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
  const left = Math.min(92, w * 0.26), right = w - 8;
  const sx = (v) => left + ((v - lo) / (hi - lo || 1)) * (right - left - 52);
  const rh = (h - 30) / rows.length;
  ctx.strokeStyle = '#bbb5a5';
  ctx.beginPath(); ctx.moveTo(sx(0), 4); ctx.lineTo(sx(0), h - 24); ctx.stroke();
  rows.forEach(([name, a, b, col], i) => {
    const yy = 6 + i * rh + rh / 2;
    ctx.fillStyle = '#23261f';
    ctx.textAlign = 'right';
    ctx.fillText(name, left - 6, yy);
    ctx.fillStyle = col;
    const x0 = sx(Math.min(a, b)), x1 = sx(Math.max(a, b));
    ctx.fillRect(x0, yy - rh * 0.3, Math.max(1.5, x1 - x0), rh * 0.6);
    ctx.fillStyle = '#23261f';
    ctx.textAlign = 'left';
    const d = i === 1 ? s.phi[0] : i === 2 ? s.phi[1] : b;
    ctx.fillText((d >= 0 ? '+' : '') + d.toFixed(3), x1 + 4, yy);
  });
  ctx.textAlign = 'left';
  ctx.fillStyle = '#555b4d';
  ctx.fillText(`P(orange) = ${sigmoid(s.margin).toFixed(3)}`, 4, h - 10);
}

function render() {
  const n = state.points.length;
  let loss = 0, right = 0;
  for (const [x, y, c] of state.points) {
    const p = Math.min(Math.max(sigmoid(margin(state.base, state.trees, x, y)), 1e-15), 1 - 1e-15);
    loss -= c ? Math.log(p) : Math.log(1 - p);
    right += (p > 0.5) === (c === 1);
  }
  $('status').textContent = n
    ? `Round ${state.shown} · ${n} points · log-loss ${(loss / n).toFixed(4)} · accuracy ${(100 * right / n).toFixed(1)}%`
    : 'No points yet: choose a paint colour and click the square.';
  $('source').textContent = state.replay
    ? 'Trees come from the native C++ recording of this preset.'
    : 'Trees are trained in your browser by the JavaScript port.';
  $('treeIdx').max = String(Math.max(1, state.trees.length));
  if (+$('treeIdx').value > state.trees.length) $('treeIdx').value = String(Math.max(1, state.trees.length));
  drawSurface();
  drawTree();
  drawShap();
}

// ---- events ----

function pointerAt(e) {
  const r = $('surface').getBoundingClientRect();
  return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, 1 - (e.clientY - r.top) / r.height))];
}

let painting = false;
function paint(e) {
  const [x, y] = pointerAt(e);
  const c = state.mode === 'paint-1' ? 1 : 0;
  const last = state.points[state.points.length - 1];
  if (last && Math.hypot(last[0] - x, last[1] - y) < 0.02) return;
  state.points.push([x, y, c]);
  state.replay = null;
  painting = true;
  resetModel();
}

$('surface').addEventListener('pointerdown', (e) => {
  if (state.mode === 'explain') {
    state.selected = pointerAt(e);
    render();
  } else {
    $('surface').setPointerCapture(e.pointerId);
    paint(e);
  }
});
$('surface').addEventListener('pointermove', (e) => { if (painting && state.mode !== 'explain') paint(e); });
window.addEventListener('pointerup', () => { painting = false; });
document.querySelectorAll('input[name=mode]').forEach((r) => r.addEventListener('change', () => { state.mode = r.value; }));
$('preset').addEventListener('change', () => { state.selected = [0.5, 0.5]; loadPreset($('preset').value); });
$('step').addEventListener('click', () => addRounds(1));
$('step10').addEventListener('click', () => addRounds(10));
$('reset').addEventListener('click', () => {
  const pr = rec.presets.find((p) => p.name === $('preset').value);
  state.replay = pr && matchesRecording() && JSON.stringify(pr.points) === JSON.stringify(state.points) ? pr : null;
  resetModel();
});
$('clear').addEventListener('click', () => { state.points = []; state.replay = null; state.selected = null; resetModel(); });
for (const id of ['depth', 'eta', 'lambda']) {
  $(id).addEventListener('input', () => {
    $(id + 'Out').textContent = $(id).value;
    $('reset').click();
  });
}
$('treeIdx').addEventListener('input', drawTree);
window.addEventListener('resize', render);

loadPreset('moons');
addRounds(10);
state.selected = [0.5, 0.5];
render();
