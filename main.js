// main.js — wires UI, optimizer loop, triangulation, energy, rendering.

const tf = globalThis.tf;
import { MANIFOLDS } from './manifolds.js';
import { delaunay2D } from './triangulation.js';
import { dihedralEnergy, repulsionEnergy, readDihedrals } from './dihedral.js';
import { Renderer } from './renderer.js';
import { createExperimentConfig } from '../../js/experiment-config.js';

const $ = (id) => document.getElementById(id);
let expConfig = null;

const DEFAULTS = {
  numPoints: 40,
  manifold: 'plane',
  functional: 'flatness',
  direction: 'min',
  lr: 10,
  lambdaDih: 10,
  lambdaRep: 10,
  retri: 10,
  clip: 10,
  showMesh: true,
  showPoints: true,
  colorDih: true,
};

const state = {
  running: false,
  step: 0,
  k: DEFAULTS.numPoints,
  manifoldKey: DEFAULTS.manifold,
  points: null, // tf.variable [k, paramDim]
  optimizer: null,
  tri: [],
  edges: [],
  triTensor: null,
  edgeT1: null,
  edgeT2: null,
  lastEnergy: 0,
  renderer: null,
};

// ---- UI bindings --------------------------------------------------------
function bindSlider(id, valId, transform, onChange) {
  const el = $(id),
    lbl = $(valId);
  const update = () => {
    const v = transform(+el.value);
    if (lbl) lbl.textContent = typeof v === 'number' ? formatNum(v) : v;
    if (onChange) onChange(v);
    if (expConfig) expConfig.notifyChange();
  };
  el.addEventListener('input', update);
  // Populate label immediately, but defer onChange until after module init
  // to avoid touching not-yet-initialized const bindings (temporal dead zone).
  const v = transform(+el.value);
  if (lbl) lbl.textContent = typeof v === 'number' ? formatNum(v) : v;
  return () => transform(+el.value);
}

function setSliderDom(id, valId, rawVal, transform) {
  const el = $(id);
  const lbl = $(valId);
  if (el) el.value = String(rawVal);
  const v = transform(+rawVal);
  if (lbl) lbl.textContent = typeof v === 'number' ? formatNum(v) : v;
}

function formatNum(v) {
  if (v >= 100) return v.toFixed(0);
  if (v >= 1) return v.toFixed(1);
  return v.toFixed(3);
}

const getLR = bindSlider(
  'lr',
  'lrVal',
  (v) => v / 1000,
  () => rebuildOptimizer()
);
const getLambdaDih = bindSlider('lambdaDih', 'lambdaDihVal', (v) => v / 10);
const getLambdaRep = bindSlider('lambdaRep', 'lambdaRepVal', (v) => v / 100);
const getRetri = bindSlider('retri', 'retriVal', (v) => v | 0);
const getClip = bindSlider('clip', 'clipVal', (v) => v / 10);
bindSlider(
  'numPoints',
  'numPointsVal',
  (v) => v | 0,
  (v) => {
    state.k = v;
    resetPoints();
    if (!state.running && state.renderer) renderFrame();
  }
);

$('manifold').addEventListener('change', (e) => {
  state.manifoldKey = e.target.value;
  resetPoints();
  if (!state.running && state.renderer) renderFrame();
  if (expConfig) expConfig.notifyChange();
});
$('functional').addEventListener('change', () => expConfig?.notifyChange());
$('direction').addEventListener('change', () => expConfig?.notifyChange());

for (const id of ['showMesh', 'showPoints', 'colorDih']) {
  $(id).addEventListener('change', () => {
    if (!state.running && state.renderer) renderFrame();
    if (expConfig) expConfig.notifyChange();
  });
}

function startRun() {
  if (state.running) return;
  state.running = true;
  loop();
}

function stopRun() {
  state.running = false;
}

$('run').addEventListener('click', startRun);
$('pause').addEventListener('click', stopRun);
$('reset').addEventListener('click', () => {
  resetPoints();
  if (!state.running && state.renderer) renderFrame();
});

const resetCamBtn = $('btn-reset-camera');
if (resetCamBtn) {
  resetCamBtn.addEventListener('click', () => {
    if (!state.renderer) return;
    state.renderer.resetCamera();
    if (!state.running) renderFrame();
    if (expConfig) expConfig.notifyChange();
    window.ExperimentUI?.toast('Camera reset');
  });
}

const resetDefaultsBtn = $('btn-reset-defaults');
if (resetDefaultsBtn) {
  resetDefaultsBtn.addEventListener('click', () => {
    if (expConfig) expConfig.resetDefaults({ push: true });
  });
}

document.addEventListener('keydown', (e) => {
  const tag = e.target && e.target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
  if (e.code === 'Space') {
    e.preventDefault();
    if (state.running) stopRun();
    else startRun();
  }
});

// ---- optimizer ----------------------------------------------------------
function rebuildOptimizer() {
  if (state.optimizer) state.optimizer = null;
  state.optimizer = tf.train.adam(getLR());
}

// ---- point lifecycle ----------------------------------------------------
function resetPoints() {
  state.step = 0;
  state.lastEnergy = 0;
  const M = MANIFOLDS[state.manifoldKey];
  const seed = M.seed(state.k);
  if (state.points) state.points.dispose();
  state.points = tf.variable(tf.tensor2d(seed, [state.k, M.paramDim]), true);
  rebuildOptimizer();
  retriangulate();
}

// Project world coords to a 2D plane for Delaunay connectivity.
function projectFor2D(coords3, M) {
  const k = coords3.length / 3;
  const pts = new Array(k);
  if (M.is2D) {
    for (let i = 0; i < k; i++) pts[i] = [coords3[i * 3], coords3[i * 3 + 1]];
  } else if (state.manifoldKey === 'sphere') {
    // stereographic-ish: use (x,y)/(1.5 - z)
    for (let i = 0; i < k; i++) {
      const z = coords3[i * 3 + 2];
      const denom = 1.6 - z;
      pts[i] = [coords3[i * 3] / denom, coords3[i * 3 + 1] / denom];
    }
  } else {
    // use the stored parameters (u,v) directly for torus/saddle
    for (let i = 0; i < k; i++) pts[i] = [coords3[i * 3], coords3[i * 3 + 1]];
  }
  return pts;
}

function retriangulate() {
  const M = MANIFOLDS[state.manifoldKey];
  tf.tidy(() => {
    const coords = M.embed(state.points);
    const flat = coords.dataSync();
    let pts2d;
    if (M.is2D || state.manifoldKey === 'sphere') {
      pts2d = projectFor2D(flat, M);
    } else {
      // torus/saddle: triangulate in parameter space
      const params = state.points.dataSync();
      const k = state.k;
      pts2d = new Array(k);
      for (let i = 0; i < k; i++) pts2d[i] = [params[i * M.paramDim], params[i * M.paramDim + 1]];
    }
    const { triangles, edges } = delaunay2D(pts2d);
    state.tri = triangles;
    state.edges = edges;
  });

  // build tensors
  if (state.triTensor) state.triTensor.dispose();
  if (state.edgeT1) state.edgeT1.dispose();
  if (state.edgeT2) state.edgeT2.dispose();

  if (state.tri.length && state.edges.length) {
    const triFlat = [];
    for (const t of state.tri) triFlat.push(t[0], t[1], t[2]);
    state.triTensor = tf.tensor2d(triFlat, [state.tri.length, 3], 'int32');
    state.edgeT1 = tf.tensor1d(
      state.edges.map((e) => e.t1),
      'int32'
    );
    state.edgeT2 = tf.tensor1d(
      state.edges.map((e) => e.t2),
      'int32'
    );
  } else {
    state.triTensor = null;
    state.edgeT1 = null;
    state.edgeT2 = null;
  }
}

// ---- one optimization step ---------------------------------------------
function trainStep() {
  const M = MANIFOLDS[state.manifoldKey];
  if (!state.triTensor) return;

  const opts = {
    functional: $('functional').value,
    direction: $('direction').value,
    lambdaDih: getLambdaDih(),
  };
  const lambdaRep = getLambdaRep();
  const clipNorm = getClip();

  let energyVal = 0;

  const lossFn = () => {
    const coords = M.embed(state.points);
    let e = dihedralEnergy(coords, state.triTensor, state.edgeT1, state.edgeT2, opts);
    if (lambdaRep > 0) e = e.add(repulsionEnergy(coords, lambdaRep));
    return e;
  };

  // gradient + clipping
  const { value, grads } = tf.variableGrads(lossFn, [state.points]);
  energyVal = value.dataSync()[0];
  value.dispose();

  // clip by global norm
  tf.tidy(() => {
    const g = grads[state.points.name];
    const gnorm = g.norm().dataSync()[0];
    let scale = 1;
    if (gnorm > clipNorm && gnorm > 0) scale = clipNorm / gnorm;
    const clipped = g.mul(scale);
    state.optimizer.applyGradients({ [state.points.name]: clipped });
  });
  for (const k in grads) grads[k].dispose();

  state.lastEnergy = energyVal;
  state.step++;
}

// ---- render + HUD -------------------------------------------------------
let renderPending = false;
function schedulePausedRender() {
  if (state.running || renderPending || !state.renderer || !state.points) return;
  renderPending = true;
  requestAnimationFrame(async () => {
    renderPending = false;
    await renderFrame();
  });
}

async function renderFrame() {
  if (!state.renderer || !state.points) return;
  const M = MANIFOLDS[state.manifoldKey];
  const coords = M.embed(state.points);
  const flat = await coords.data();

  let phiArr = null;
  if (state.triTensor) {
    phiArr = await readDihedrals(coords, state.triTensor, state.edgeT1, state.edgeT2);
  }
  coords.dispose();

  const opts = {
    is2D: M.is2D,
    showMesh: $('showMesh').checked,
    showPoints: $('showPoints').checked,
    colorDih: $('colorDih').checked,
  };
  state.renderer.draw(flat, state.tri, state.edges, phiArr, opts);

  // HUD stats
  let phiStats = '';
  let phiShort = '';
  if (phiArr && phiArr.length) {
    let mn = Infinity,
      mx = -Infinity,
      sum = 0;
    for (const p of phiArr) {
      mn = Math.min(mn, p);
      mx = Math.max(mx, p);
      sum += p;
    }
    const mean = sum / phiArr.length;
    const meanDeg = ((mean * 180) / Math.PI).toFixed(1);
    phiStats =
      `φ mean ${meanDeg}°  ` +
      `[${((mn * 180) / Math.PI).toFixed(1)}°, ${((mx * 180) / Math.PI).toFixed(1)}°]`;
    phiShort = ` · φ ${meanDeg}°`;
  }
  const hudEl = $('hud');
  if (hudEl) {
    hudEl.textContent =
      `step ${state.step}\n` +
      `energy ${state.lastEnergy.toExponential(3)}\n` +
      `edges ${state.edges.length}  tris ${state.tri.length}\n` +
      phiStats +
      `\ntensors ${tf.memory().numTensors}`;
  }
  const telemetryEl = $('telemetry');
  if (telemetryEl) {
    telemetryEl.textContent = `step ${state.step} · E ${state.lastEnergy.toExponential(2)}${phiShort}`;
  }
}

// ---- main loop ----------------------------------------------------------
async function loop() {
  if (!state.running) {
    await renderFrame();
    return;
  }
  // several optimization steps per frame
  for (let i = 0; i < 3; i++) {
    if (state.step % getRetri() === 0 && state.step > 0) retriangulate();
    trainStep();
  }
  await renderFrame();
  requestAnimationFrame(loop);
}

// ---- config-centric schema, presets & URL/favorites lifecycle -----------
const CONFIG_SCHEMA = {
  numPoints: { type: 'int', min: 4, max: 200, default: 40, structural: true, urlKey: 'n' },
  manifold: {
    type: 'enum',
    options: ['plane', 'sphere', 'torus', 'saddle'],
    default: 'plane',
    structural: true,
    urlKey: 'm',
  },
  functional: {
    type: 'enum',
    options: ['flatness', 'uniform', 'maxfold', 'smoothness', 'entropy'],
    default: 'flatness',
    urlKey: 'fn',
  },
  direction: { type: 'enum', options: ['min', 'max'], default: 'min', urlKey: 'dir' },
  lr: { type: 'float', min: 0.001, max: 0.2, precision: 3, default: 0.01 },
  lambdaDih: { type: 'float', min: 0, max: 10, precision: 1, default: 1.0, urlKey: 'ldih' },
  lambdaRep: { type: 'float', min: 0, max: 1, precision: 2, default: 0.1, urlKey: 'lrep' },
  retri: { type: 'int', min: 1, max: 60, default: 10 },
  clip: { type: 'float', min: 0.1, max: 10, precision: 1, default: 1.0 },
  showMesh: { type: 'bool', default: true, urlKey: 'mesh' },
  showPoints: { type: 'bool', default: true, urlKey: 'pts' },
  colorDih: { type: 'bool', default: true, urlKey: 'cdih' },
  camera: {
    type: 'json',
    category: 'camera',
    default: { yaw: 0.6, pitch: 0.5, zoom: 1.0 },
  },
};

const PRESETS = {
  default: {
    label: 'Flat Plane',
    description: '40 vertices on the 2D plane minimizing dihedral flatness.',
    params: {},
  },
  'sphere-uniform': {
    label: 'Uniform Sphere',
    description: '60 vertices on the 3D sphere converging toward uniform dihedral angles.',
    params: {
      manifold: 'sphere',
      numPoints: 60,
      functional: 'uniform',
      direction: 'min',
      lr: 0.015,
      lambdaDih: 1.5,
      lambdaRep: 0.12,
    },
  },
  'torus-creases': {
    label: 'Torus Creases',
    description: '70 vertices on a 3D torus maximizing sharp folded ridges.',
    params: {
      manifold: 'torus',
      numPoints: 70,
      functional: 'maxfold',
      direction: 'max',
      lr: 0.012,
      lambdaDih: 2.0,
      lambdaRep: 0.08,
      retri: 8,
    },
  },
  'saddle-entropy': {
    label: 'Saddle Entropy',
    description: '55 vertices on a hyperbolic saddle minimizing dihedral angle entropy.',
    params: {
      manifold: 'saddle',
      numPoints: 55,
      functional: 'entropy',
      direction: 'min',
      lr: 0.015,
      lambdaDih: 1.8,
      lambdaRep: 0.1,
    },
  },
};

function readDomState() {
  const cam = state.renderer
    ? {
        yaw: Math.round(state.renderer.yaw * 1000) / 1000,
        pitch: Math.round(state.renderer.pitch * 1000) / 1000,
        zoom: Math.round(state.renderer.zoom * 1000) / 1000,
      }
    : { yaw: 0.6, pitch: 0.5, zoom: 1.0 };
  return {
    numPoints: state.k,
    manifold: state.manifoldKey,
    functional: $('functional').value,
    direction: $('direction').value,
    lr: getLR(),
    lambdaDih: getLambdaDih(),
    lambdaRep: getLambdaRep(),
    retri: getRetri(),
    clip: getClip(),
    showMesh: $('showMesh').checked,
    showPoints: $('showPoints').checked,
    colorDih: $('colorDih').checked,
    camera: cam,
  };
}

function applyDomState(s, { structural }) {
  state.k = s.numPoints;
  state.manifoldKey = s.manifold;

  setSliderDom('numPoints', 'numPointsVal', s.numPoints, (v) => v | 0);
  $('manifold').value = s.manifold;
  $('functional').value = s.functional;
  $('direction').value = s.direction;
  setSliderDom('lr', 'lrVal', Math.round(s.lr * 1000), (v) => v / 1000);
  setSliderDom('lambdaDih', 'lambdaDihVal', Math.round(s.lambdaDih * 10), (v) => v / 10);
  setSliderDom('lambdaRep', 'lambdaRepVal', Math.round(s.lambdaRep * 100), (v) => v / 100);
  setSliderDom('retri', 'retriVal', Math.round(s.retri), (v) => v | 0);
  setSliderDom('clip', 'clipVal', Math.round(s.clip * 10), (v) => v / 10);

  $('showMesh').checked = Boolean(s.showMesh);
  $('showPoints').checked = Boolean(s.showPoints);
  $('colorDih').checked = Boolean(s.colorDih);

  if (state.renderer && s.camera && typeof s.camera === 'object') {
    if (Number.isFinite(s.camera.yaw)) state.renderer.yaw = s.camera.yaw;
    if (Number.isFinite(s.camera.pitch)) {
      const lim = Math.PI / 2 - 0.01;
      state.renderer.pitch = Math.max(-lim, Math.min(lim, s.camera.pitch));
    }
    if (Number.isFinite(s.camera.zoom)) {
      state.renderer.zoom = Math.max(0.2, Math.min(5, s.camera.zoom));
    }
  }

  if (structural || !state.points) {
    stopRun();
    resetPoints();
  } else {
    rebuildOptimizer();
  }
  if (!state.running && state.renderer) renderFrame();
}

// ---- boot ---------------------------------------------------------------
async function boot() {
  await tf.ready();
  state.renderer = new Renderer($('view'), () => {
    schedulePausedRender();
    if (expConfig) expConfig.notifyChange();
  });

  const stage = $('canvas-wrap');
  const handleResize = () => {
    state.renderer.resize();
    schedulePausedRender();
  };
  if (typeof ResizeObserver === 'function' && stage) {
    new ResizeObserver(handleResize).observe(stage);
  }
  window.addEventListener('resize', handleResize);

  document.addEventListener('themechange', () => {
    state.renderer.syncColors();
    schedulePausedRender();
  });

  expConfig = createExperimentConfig({
    slug: 'dihedral',
    version: 1,
    schema: CONFIG_SCHEMA,
    presets: PRESETS,
    getState: readDomState,
    applyState: applyDomState,
    isRunning: () => state.running,
    onVisibilityPause: () => stopRun(),
    onVisibilityResume: () => startRun(),
    onLaunchFlags: ({ autoplay, warmup }) => {
      if (warmup > 0) {
        const steps = Math.min(warmup, 500);
        for (let i = 0; i < steps; i++) {
          if (state.step % getRetri() === 0 && state.step > 0) retriangulate();
          trainStep();
        }
        renderFrame();
      }
      if (autoplay === true) {
        startRun();
      } else if (autoplay === false) {
        stopRun();
      }
    },
  });
  await expConfig.ready;
}

boot();
