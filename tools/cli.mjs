#!/usr/bin/env node
/**
 * Dihedral Attractors — Headless Node.js CLI (using local TensorFlow.js CPU backend)
 *
 * Subcommands:
 *   run      --config <file.json | url> [--preset <name>] [--steps N] [--seed S] [--out dir]
 *   sweep    [--steps N] [--seed S] [--out dir]
 *   discover [--steps N] [--seed S] [--out dir]
 *   verify   [--recipes <path>] [--steps N]
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  RECIPES_SCHEMA_URI,
  buildConfigEnvelope,
  buildShareUrl,
  loadConfigInput,
  loadRecipesFile,
} from '../../../scripts/lib/experiment-cli-kit.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EXP_ROOT = path.resolve(__dirname, '..');
const SLUG = 'dihedral';

// Load local tf.min.js into globalThis before dynamically importing manifolds.js & dihedral.js
const tfPath = path.resolve(EXP_ROOT, '..', 'mesh', 'js', 'tf.min.js');
const require = createRequire(import.meta.url);
if (!globalThis.tf) {
  const mod = { exports: {} };
  const fn = new Function('require', 'module', 'exports', 'global', readFileSync(tfPath, 'utf8'));
  fn(require, mod, mod.exports, globalThis);
  globalThis.tf = mod.exports && mod.exports.tensor2d ? mod.exports : globalThis.tf;
}
const tf = globalThis.tf;
await tf.setBackend('cpu');
await tf.ready();

const { MANIFOLDS } = await import('../manifolds.js');
const { delaunay2D } = await import('../triangulation.js');
const { dihedralEnergy, repulsionEnergy, readDihedrals } = await import('../dihedral.js');

const DEFAULTS = {
  numPoints: 40,
  manifold: 'plane',
  functional: 'flatness',
  direction: 'min',
  lr: 0.01,
  lambdaDih: 1.0,
  lambdaRep: 0.1,
  retri: 10,
  clip: 1.0,
  showMesh: true,
  showPoints: true,
  colorDih: true,
};

const URL_KEYS = {
  numPoints: 'n',
  manifold: 'm',
  functional: 'fn',
  direction: 'dir',
  lr: 'lr',
  lambdaDih: 'ldih',
  lambdaRep: 'lrep',
  retri: 'retri',
  clip: 'clip',
  showMesh: 'mesh',
  showPoints: 'pts',
  colorDih: 'cdih',
};

const KEY_TO_PROP = Object.fromEntries(Object.entries(URL_KEYS).map(([p, k]) => [k, p]));

const PRESETS = {
  default: {},
  'sphere-uniform': {
    manifold: 'sphere',
    numPoints: 60,
    functional: 'uniform',
    direction: 'min',
    lr: 0.015,
    lambdaDih: 1.5,
    lambdaRep: 0.12,
  },
  'torus-creases': {
    manifold: 'torus',
    numPoints: 70,
    functional: 'maxfold',
    direction: 'max',
    lr: 0.012,
    lambdaDih: 2.0,
    lambdaRep: 0.08,
    retri: 8,
  },
  'saddle-entropy': {
    manifold: 'saddle',
    numPoints: 55,
    functional: 'entropy',
    direction: 'min',
    lr: 0.015,
    lambdaDih: 1.8,
    lambdaRep: 0.1,
  },
};

function withSeed(seed, fn) {
  const orig = Math.random;
  let a = seed >>> 0;
  Math.random = () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  try {
    return fn();
  } finally {
    Math.random = orig;
  }
}

function normalizeParams(raw = {}) {
  const mapped = {};
  for (const [k, v] of Object.entries(raw)) {
    mapped[KEY_TO_PROP[k] || k] = v;
  }
  const p = { ...DEFAULTS, ...mapped };
  p.numPoints = Math.max(4, Math.min(200, Math.round(Number(p.numPoints))));
  p.lr = Number(p.lr);
  p.lambdaDih = Number(p.lambdaDih);
  p.lambdaRep = Number(p.lambdaRep);
  p.retri = Math.max(1, Math.min(60, Math.round(Number(p.retri))));
  p.clip = Number(p.clip);
  if (!MANIFOLDS[p.manifold]) throw new Error(`Unknown manifold "${p.manifold}"`);
  return p;
}

function diffFromDefaults(p) {
  const diff = {};
  for (const [k, defVal] of Object.entries(DEFAULTS)) {
    if (p[k] !== undefined && p[k] !== defVal) diff[k] = p[k];
  }
  return diff;
}

function toUrlParams(diff) {
  const out = {};
  for (const [k, v] of Object.entries(diff)) {
    out[URL_KEYS[k] || k] = v;
  }
  return out;
}

function projectFor2D(coords3, M, manifoldKey) {
  const k = coords3.length / 3;
  const pts = new Array(k);
  if (M.is2D) {
    for (let i = 0; i < k; i++) pts[i] = [coords3[i * 3], coords3[i * 3 + 1]];
  } else if (manifoldKey === 'sphere') {
    for (let i = 0; i < k; i++) {
      const z = coords3[i * 3 + 2];
      const denom = 1.6 - z;
      pts[i] = [coords3[i * 3] / denom, coords3[i * 3 + 1] / denom];
    }
  } else {
    for (let i = 0; i < k; i++) pts[i] = [coords3[i * 3], coords3[i * 3 + 1]];
  }
  return pts;
}

function phiSummary(phiArr) {
  if (!phiArr || !phiArr.length) return { meanDeg: 0, stdDeg: 0, minDeg: 0, maxDeg: 0, spanDeg: 0 };
  let mn = Infinity;
  let mx = -Infinity;
  let sum = 0;
  for (const p of phiArr) {
    if (p < mn) mn = p;
    if (p > mx) mx = p;
    sum += p;
  }
  const mean = sum / phiArr.length;
  let vsum = 0;
  for (const p of phiArr) vsum += (p - mean) ** 2;
  const std = Math.sqrt(vsum / phiArr.length);
  const radToDeg = 180 / Math.PI;
  return {
    meanDeg: Number((mean * radToDeg).toFixed(2)),
    stdDeg: Number((std * radToDeg).toFixed(2)),
    minDeg: Number((mn * radToDeg).toFixed(2)),
    maxDeg: Number((mx * radToDeg).toFixed(2)),
    spanDeg: Number(((mx - mn) * radToDeg).toFixed(2)),
  };
}

export async function simulateConfig(rawParams, { steps = 80, seed = 1337, recordSeries = false } = {}) {
  const p = normalizeParams(rawParams);
  const M = MANIFOLDS[p.manifold];
  const initSeed = withSeed(seed, () => M.seed(p.numPoints));
  const points = tf.variable(tf.tensor2d(initSeed, [p.numPoints, M.paramDim]), true);
  const optimizer = tf.train.adam(p.lr);

  let tri = [];
  let edges = [];
  let triTensor = null;
  let edgeT1 = null;
  let edgeT2 = null;

  function retriangulate() {
    tf.tidy(() => {
      const coords = M.embed(points);
      const flat = coords.dataSync();
      let pts2d;
      if (M.is2D || p.manifold === 'sphere') {
        pts2d = projectFor2D(flat, M, p.manifold);
      } else {
        const paramsArr = points.dataSync();
        pts2d = new Array(p.numPoints);
        for (let i = 0; i < p.numPoints; i++) {
          pts2d[i] = [paramsArr[i * M.paramDim], paramsArr[i * M.paramDim + 1]];
        }
      }
      const res = delaunay2D(pts2d);
      tri = res.triangles;
      edges = res.edges;
    });
    if (triTensor) triTensor.dispose();
    if (edgeT1) edgeT1.dispose();
    if (edgeT2) edgeT2.dispose();
    if (tri.length && edges.length) {
      const flatTri = [];
      for (const t of tri) flatTri.push(t[0], t[1], t[2]);
      triTensor = tf.tensor2d(flatTri, [tri.length, 3], 'int32');
      edgeT1 = tf.tensor1d(edges.map((e) => e.t1), 'int32');
      edgeT2 = tf.tensor1d(edges.map((e) => e.t2), 'int32');
    } else {
      triTensor = null;
      edgeT1 = null;
      edgeT2 = null;
    }
  }

  retriangulate();

  const readCurrentPhi = async () => {
    if (!triTensor) return [];
    const coords = M.embed(points);
    const arr = await readDihedrals(coords, triTensor, edgeT1, edgeT2);
    coords.dispose();
    return arr;
  };

  const initialPhi = phiSummary(await readCurrentPhi());
  let initialEnergy = null;
  let finalEnergy = 0;
  let retriCount = 0;
  const series = [];

  for (let s = 0; s < steps; s++) {
    if (s > 0 && s % p.retri === 0) {
      retriangulate();
      retriCount++;
    }
    if (!triTensor) break;

    const lossFn = () => {
      const coords = M.embed(points);
      let e = dihedralEnergy(coords, triTensor, edgeT1, edgeT2, {
        functional: p.functional,
        direction: p.direction,
        lambdaDih: p.lambdaDih,
      });
      if (p.lambdaRep > 0) e = e.add(repulsionEnergy(coords, p.lambdaRep));
      return e;
    };

    const { value, grads } = tf.variableGrads(lossFn, [points]);
    finalEnergy = value.dataSync()[0];
    if (initialEnergy === null) initialEnergy = finalEnergy;
    value.dispose();

    tf.tidy(() => {
      const g = grads[points.name];
      const gnorm = g.norm().dataSync()[0];
      let scale = 1;
      if (gnorm > p.clip && gnorm > 0) scale = p.clip / gnorm;
      optimizer.applyGradients({ [points.name]: g.mul(scale) });
    });
    for (const k in grads) grads[k].dispose();

    if (recordSeries && (s % 10 === 0 || s === steps - 1)) {
      series.push({ step: s + 1, energy: Number(finalEnergy.toFixed(6)), edges: edges.length, tris: tri.length });
    }
  }

  const finalPhi = phiSummary(await readCurrentPhi());

  points.dispose();
  if (triTensor) triTensor.dispose();
  if (edgeT1) edgeT1.dispose();
  if (edgeT2) edgeT2.dispose();
  optimizer.dispose();

  const diff = diffFromDefaults(p);
  const envelope = buildConfigEnvelope({
    experiment: SLUG,
    version: 1,
    params: diff,
  });
  const url = buildShareUrl({
    baseHref: '../../index.html',
    params: toUrlParams(diff),
    autoplay: true,
    warmup: steps,
  });

  return {
    experiment: SLUG,
    params: diff,
    resolvedParams: p,
    envelope,
    url,
    metrics: {
      steps,
      triangles: tri.length,
      interiorEdges: edges.length,
      retriangulations: retriCount,
      initialEnergy: Number((initialEnergy ?? 0).toFixed(5)),
      finalEnergy: Number(finalEnergy.toFixed(5)),
      energyDrop: Number(((initialEnergy ?? 0) - finalEnergy).toFixed(5)),
      initialPhiStdDeg: initialPhi.stdDeg,
      finalPhiMeanDeg: finalPhi.meanDeg,
      finalPhiStdDeg: finalPhi.stdDeg,
      finalPhiSpanDeg: finalPhi.spanDeg,
      finalPhiMinDeg: finalPhi.minDeg,
      finalPhiMaxDeg: finalPhi.maxDeg,
    },
    series,
  };
}

function parseArgs(argv) {
  const cmd = argv[0] && !argv[0].startsWith('-') ? argv[0] : 'help';
  const flags = {};
  for (let i = cmd === 'help' ? 0 : 1; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const key = a.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) flags[key] = true;
      else {
        flags[key] = next;
        i++;
      }
    }
  }
  return { cmd, flags };
}

function buildSweepCandidates() {
  return [
    { label: 'plane-flatness-null', params: {} },
    {
      label: 'sphere-icosahedral-12',
      params: { manifold: 'sphere', numPoints: 12, functional: 'uniform', direction: 'min', lr: 0.02, lambdaDih: 1.5, lambdaRep: 0.12 },
    },
    { label: 'sphere-uniform-60', params: { ...PRESETS['sphere-uniform'] } },
    { label: 'torus-creases-maxfold', params: { ...PRESETS['torus-creases'] } },
    { label: 'saddle-fold-entropy', params: { ...PRESETS['saddle-entropy'] } },
    {
      label: 'sphere-unrepelled-collapse',
      params: { manifold: 'sphere', numPoints: 36, functional: 'maxfold', direction: 'min', lr: 0.03, lambdaDih: 2.0, lambdaRep: 0, retri: 1, clip: 5.0 },
    },
  ];
}

async function cmdRun(flags) {
  let raw = {};
  let launchFlags = {};
  if (flags.preset) {
    if (!PRESETS[flags.preset]) throw new Error(`Unknown preset "${flags.preset}"`);
    Object.assign(raw, PRESETS[flags.preset]);
  }
  if (flags.config) {
    const loaded = loadConfigInput(flags.config);
    if (loaded.preset && PRESETS[loaded.preset]) Object.assign(raw, PRESETS[loaded.preset]);
    Object.assign(raw, loaded.params);
    launchFlags = loaded.launchFlags || {};
  }
  for (const k of Object.keys(DEFAULTS)) {
    if (flags[k] !== undefined) raw[k] = flags[k];
  }
  const steps = Number(flags.steps ?? launchFlags.warmup ?? 80);
  const seed = Number(flags.seed ?? launchFlags.seed ?? 1337);
  const result = await simulateConfig(raw, { steps, seed, recordSeries: true });
  if (flags.out) {
    const outDir = path.resolve(flags.out);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(path.join(outDir, 'summary.json'), JSON.stringify({ ...result, series: undefined }, null, 2) + '\n');
    writeFileSync(path.join(outDir, 'timeseries.jsonl'), result.series.map((r) => JSON.stringify(r)).join('\n') + '\n');
  }
  console.log(JSON.stringify({ ...result, series: undefined }, null, 2));
}

async function cmdSweep(flags) {
  const steps = Number(flags.steps ?? 80);
  const seed = Number(flags.seed ?? 1337);
  const rows = [];
  for (const c of buildSweepCandidates()) {
    rows.push({ label: c.label, ...(await simulateConfig(c.params, { steps, seed })) });
  }
  if (flags.out) {
    const outDir = path.resolve(flags.out);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(
      path.join(outDir, 'results.jsonl'),
      rows.map((r) => JSON.stringify({ label: r.label, params: r.params, metrics: r.metrics, url: r.url })).join('\n') + '\n'
    );
  }
  console.table(
    rows.map((r) => ({
      label: r.label,
      edges: r.metrics.interiorEdges,
      E0: r.metrics.initialEnergy,
      Ef: r.metrics.finalEnergy,
      dE: r.metrics.energyDrop,
      phiMean: r.metrics.finalPhiMeanDeg,
      phiStd: r.metrics.finalPhiStdDeg,
      span: r.metrics.finalPhiSpanDeg,
    }))
  );
}

async function cmdDiscover(flags) {
  const steps = Number(flags.steps ?? 80);
  const seed = Number(flags.seed ?? 1337);
  const rows = [];
  for (const c of buildSweepCandidates()) {
    rows.push({ label: c.label, ...(await simulateConfig(c.params, { steps, seed })) });
  }
  const catalog = {
    $schema: RECIPES_SCHEMA_URI,
    experiment: SLUG,
    recipes: rows.map((r, i) => ({
      id: `R${i + 1}-${r.label}`,
      phenomenonId: `P${i + 1}`,
      title: r.label,
      regime: r.resolvedParams.manifold,
      envelope: r.envelope,
      launchFlags: { autoplay: true, warmup: steps },
      url: r.url,
      metrics: r.metrics,
      summary: `Discovered ${r.label}: E=${r.metrics.initialEnergy}→${r.metrics.finalEnergy}, φ=${r.metrics.finalPhiMeanDeg}° ± ${r.metrics.finalPhiStdDeg}°.`,
    })),
  };
  if (flags.out) {
    const outDir = path.resolve(flags.out);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(path.join(outDir, 'recipes.json'), JSON.stringify(catalog, null, 2) + '\n');
  } else {
    console.log(JSON.stringify(catalog, null, 2));
  }
}

async function cmdVerify(flags) {
  const steps = Number(flags.steps ?? 60);
  let failures = 0;
  const check = (name, ok, detail) => {
    console.log(`[verify] ${ok ? 'PASS' : 'FAIL'} ${name}: ${detail}`);
    if (!ok) failures++;
  };

  // 1. Determinism
  const a = await simulateConfig({ manifold: 'sphere', numPoints: 12, functional: 'uniform' }, { steps: 30, seed: 1337 });
  const b = await simulateConfig({ manifold: 'sphere', numPoints: 12, functional: 'uniform' }, { steps: 30, seed: 1337 });
  check('determinism', JSON.stringify(a.metrics) === JSON.stringify(b.metrics), `identical metrics (Ef=${a.metrics.finalEnergy}, phiStd=${a.metrics.finalPhiStdDeg}°)`);

  // 2. Energy descent on sphere uniform-dihedral
  check('energy-descent', a.metrics.energyDrop > 0 && Number.isFinite(a.metrics.finalEnergy), `E ${a.metrics.initialEnergy} → ${a.metrics.finalEnergy} (drop=${a.metrics.energyDrop})`);

  // 3. Recipes check
  const recipesPath = flags.recipes
    ? path.resolve(flags.recipes)
    : path.join(EXP_ROOT, 'docs', 'education', 'recipes.json');
  if (flags.recipes || existsSync(recipesPath)) {
    const catalog = loadRecipesFile(recipesPath);
    check('recipes-schema', catalog.$schema === RECIPES_SCHEMA_URI && catalog.experiment === SLUG, `${catalog.recipes.length} recipes`);
    for (const r of catalog.recipes) {
      const merged = { ...(r.preset && PRESETS[r.preset] ? PRESETS[r.preset] : {}), ...(r.envelope?.params || {}) };
      const res = await simulateConfig(merged, { steps: Math.min(Number(r.launchFlags?.warmup ?? steps), 80), seed: 1337 });
      const urlOk = typeof r.url === 'string' && r.url.startsWith('../../index.html');
      check(`recipe:${r.id}`, urlOk && Number.isFinite(res.metrics.finalEnergy) && res.metrics.interiorEdges > 0, `Ef=${res.metrics.finalEnergy}, phi=${res.metrics.finalPhiMeanDeg}° ± ${res.metrics.finalPhiStdDeg}°`);
    }
  }

  if (failures > 0) process.exitCode = 1;
}

const { cmd, flags } = parseArgs(process.argv.slice(2));
switch (cmd) {
  case 'run': await cmdRun(flags); break;
  case 'sweep': await cmdSweep(flags); break;
  case 'discover': await cmdDiscover(flags); break;
  case 'verify': await cmdVerify(flags); break;
  default:
    console.log(`Dihedral Attractors CLI
Usage:
  node tools/cli.mjs run --config <file.json | url> [--preset <name>] [--steps N] [--seed S] [--out dir]
  node tools/cli.mjs sweep [--steps N] [--seed S] [--out dir]
  node tools/cli.mjs discover [--steps N] [--seed S] [--out dir]
  node tools/cli.mjs verify [--recipes docs/education/recipes.json] [--steps N]
`);
}
