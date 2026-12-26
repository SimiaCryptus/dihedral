# Dihedral Attractors — Educational Exploration

Welcome to the **Dihedral Attractors** educational exploration. Climb to Rung 4 of the geometric-energy ladder — optimizing functionals over triangulation dihedral angles across the Plane, Sphere, Torus, and Hyperbolic Saddle using live TensorFlow.js autograd and Delaunay re-meshing.

## Reading & Exploration Path

| Step | Document | What You'll Learn |
| :---: | :--- | :--- |
| **1** | [01-background.md](01-background.md) | Intuition, Rung 1–4 geometric-energy ladder, dihedral math, visual vocabulary, and control-panel decoder. |
| **2** | [02-cli-and-discovery.md](02-cli-and-discovery.md) | Pure Node.js + TF.js CLI (`tools/cli.mjs`), deterministic sweep results, and confirmed recipes. |
| **3** | [03-phenomena-catalog.md](03-phenomena-catalog.md) | Field guide to all 6 confirmed phenomena (`P1`–`P6`) with clickable live 3D launch links. |
| **4** | [04-ui-experiments.md](04-ui-experiments.md) | Four hands-on **Predict → Observe → Explain → Go Further** browser labs. |
| **5** | [05-series-plan.md](05-series-plan.md) | Five-episode narrated demo curriculum and reproduction commands. |

Machine-readable recipe catalog: [recipes.json](recipes.json).

---

## Headless CLI Quickstart

Run from `experiments/dihedral/`:

```bash
# Verify determinism, energy descent, and all 6 recipes
node tools/cli.mjs verify --recipes docs/education/recipes.json

# Sweep all 6 manifold and functional regimes
node tools/cli.mjs sweep --steps 80 --seed 1337
```

---

## Narrated Video & Walkthrough Series

Open the multi-episode hub at [../../demo/series/index.html](../../demo/series/index.html):

| Episode | Walkthrough Report | Core Phenomena |
| :---: | :--- | :--- |
| **1** | [Overview & Flatness](../../demo/series/01-overview-and-flatness/index.html) | `P1` (Planar null) & 3D spherical flatness descent |
| **2** | [Uniform Folds & Polyhedra](../../demo/series/02-uniform-folds-polyhedra/index.html) | `P2` (12-vertex icosahedral) & `P3` (Geodesic sphere) |
| **3** | [Manifolds: Torus & Saddle](../../demo/series/03-manifolds-torus-and-saddle/index.html) | Mixed-curvature torus & hyperbolic saddle flows |
| **4** | [Creasing & Fold Entropy](../../demo/series/04-creasing-and-fold-entropy/index.html) | `P4` (`max-fold` sign flip) & `P5` (Gaussian-KDE entropy) |
| **5** | [Solver Dynamics & Regularization](../../demo/series/05-solver-dynamics-and-regularization/index.html) | `P6` (`λ_rep = 0` collapse, `retri`, and `clip` tuning) |
