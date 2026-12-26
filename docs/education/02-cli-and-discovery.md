# Dihedral Attractors: Headless CLI & Empirical Discovery

> **Purpose:** Document the Pure Node.js + TensorFlow.js CLI (`tools/cli.mjs`), deterministic optimization sweeps across manifolds and functionals, and the **6 empirically confirmed recipes** in [`recipes.json`](recipes.json).

---

## 1. CLI Architecture & Quickstart

### Runtime Strategy: Pure Node.js + Local TensorFlow.js CPU Backend

`tools/cli.mjs` loads the local `tf.min.js` CPU backend into `globalThis.tf` and directly imports the browser app's exact `manifolds.js`, `triangulation.js`, and `dihedral.js` modules. Seeded Mulberry32 initialization guarantees bit-for-bit deterministic Adam optimization and Delaunay re-triangulation without launching a browser.

### Quickstart Commands

Run from `experiments/dihedral/`:

```bash
# 1. Verify determinism, energy descent, and all 6 recipes
node tools/cli.mjs verify --recipes docs/education/recipes.json

# 2. Run a single preset or share URL for 80 optimization steps
node tools/cli.mjs run --preset sphere-uniform --steps 80 --seed 1337
node tools/cli.mjs run --config "../../index.html?autoplay=1#m=saddle&n=55&fn=entropy&lr=0.015&ldih=1.8" --steps 80

# 3. Sweep all 6 manifold/functional regimes
node tools/cli.mjs sweep --steps 80 --seed 1337 --out /tmp/dih-sweep

# 4. Emit candidate recipes
node tools/cli.mjs discover --steps 80 --seed 1337 --out /tmp/dih-discover
```

### CLI Flag Reference (Mapped to UI Controls)

| CLI Flag | URL Key | Default | Corresponding UI Control |
| :--- | :---: | :--- | :--- |
| `--numPoints <int>` | `n` | `40` | **Domain & Objective → Points** (`4`–`200`) |
| `--manifold <str>` | `m` | `plane` | **Manifold** (`plane`, `sphere`, `torus`, `saddle`) |
| `--functional <str>` | `fn` | `flatness` | **Functional g(φ)** (`flatness`, `uniform`, `maxfold`, `smoothness`, `entropy`) |
| `--direction <str>` | `dir` | `min` | **Extremize** (`min` \| `max`) |
| `--lr <float>` | `lr` | `0.01` | **Optimizer → Learn rate** (`0.001`–`0.200`) |
| `--lambdaDih <float>` | `ldih` | `1.0` | **λ dihedral** (`0.0`–`10.0`) |
| `--lambdaRep <float>` | `lrep` | `0.1` | **λ repulsion** (`0.00`–`1.00`) |
| `--retri <int>` | `retri` | `10` | **Re-triangulate** (`1`–`60` steps) |
| `--clip <float>` | `clip` | `1.0` | **Grad clip** (`0.1`–`10.0`) |

---

## 2. Quantitative Sweep Results (`steps = 80`, `seed = 1337`)

| Configuration | Interior Edges | `E₀` | `E_f` | `ΔE` | `φ` Mean (°) | `φ` Std (°) | `φ` Span (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `plane-flatness-null` (`R1`) | `99` | `4.05544` | `2.42418` | `1.63125` | `138.14` | `75.95` | `179.84` |
| `sphere-icosahedral-12` (`R2`) | `19` | `1.26221` | `0.46615` | `0.79606` | `104.99` | `28.08` | `85.22` |
| `sphere-uniform-60` (`R3`) | `147` | `2.23618` | `1.14424` | `1.09194` | `104.87` | `46.00` | `176.06` |
| `torus-creases-maxfold` (`R4`) | `187` | `-0.32925` | `-0.86428` | `0.53503` | `125.55` | `45.56` | `177.76` |
| `saddle-fold-entropy` (`R5`) | `142` | `-1.60060` | `-2.94388` | `1.34328` | `112.73` | `69.08` | `179.53` |
| `sphere-unrepelled-collapse` (`R6`) | `87` | `0.38013` | `-0.29381` | `0.67393` | `77.91` | `54.93` | `175.93` |

### Key Empirical Findings

1. **Tightest Uniformity on 12-Vertex Sphere (`R2`):** Minimizing `uniform` on 12 spherical points compresses dihedral standard deviation to `28.08°` (span `85.22°`) — far tighter than the 60-vertex sphere (`46.00°`) or hyperbolic saddle (`69.08°`).
2. **Maximum-Entropy Curvature Spread (`R5`):** Gaussian-KDE `entropy` on the negatively curved saddle drives energy down by `1.343` while maintaining the broadest 3D dihedral spread (`std = 69.08°`, `span = 179.53°`).
3. **Unregularized Crease Collapse (`R6`):** Setting `λ_rep = 0` with `maxfold` and per-step re-triangulation (`retri = 1`) pulls the mean dihedral angle down to `77.91°`, demonstrating why pairwise repulsion and multi-step re-triangulation intervals are essential for smooth convergence.

---

## 3. Confirmed Recipes (`docs/education/recipes.json`)

| Recipe | Phenomenon | Regime | Launch Live |
| :--- | :---: | :--- | :--- |
| `R1-plane-flatness-null` | `P1` | Planar null | [Open R1](../../index.html?autoplay=1&warmup=80) |
| `R2-sphere-icosahedral-12` | `P2` | Polyhedral uniform | [Open R2](../../index.html?autoplay=1&warmup=80#m=sphere&n=12&fn=uniform&lr=0.02&ldih=1.5&lrep=0.12) |
| `R3-sphere-uniform-60` | `P3` | Geodesic uniform | [Open R3](../../index.html?autoplay=1&warmup=80#m=sphere&n=60&fn=uniform&lr=0.015&ldih=1.5&lrep=0.12) |
| `R4-torus-creases-maxfold` | `P4` | Torus creasing | [Open R4](../../index.html?autoplay=1&warmup=80#m=torus&n=70&fn=maxfold&dir=max&lr=0.012&ldih=2&lrep=0.08&retri=8) |
| `R5-saddle-fold-entropy` | `P5` | Saddle entropy | [Open R5](../../index.html?autoplay=1&warmup=80#m=saddle&n=55&fn=entropy&lr=0.015&ldih=1.8) |
| `R6-sphere-unrepelled-collapse` | `P6` | Unrepelled collapse | [Open R6](../../index.html?autoplay=1&warmup=80#m=sphere&n=36&fn=maxfold&lr=0.03&ldih=2&lrep=0&retri=1&clip=5) |
