# Dihedral Attractors: Narrated Demo Series Plan

> **Purpose:** Curriculum and episode map connecting [`recipes.json`](recipes.json), [`03-phenomena-catalog.md`](03-phenomena-catalog.md), and the 5 automated Playwright walkthrough episodes under `e2e/demos/`.

---

## Episode Curriculum

| Ep | Slug & Report | Core Phenomena & Recipes | Key Visual Beats |
| :---: | :--- | :--- | :--- |
| **1** | [`01-overview-and-flatness`](../../demo/series/01-overview-and-flatness/index.html) | `P1` (`R1`) → 3D sphere | Planar null vs. 3D sphere `flatness` descent, 3D orbit, and toggling mesh/vertex/dihedral-color overlays. |
| **2** | [`02-uniform-folds-polyhedra`](../../demo/series/02-uniform-folds-polyhedra/index.html) | `P2` (`R2`), `P3` (`R3`) | 12-vertex spherical icosahedral convergence under `uniform-dihedral`, then scaling up to 36+ vertices. |
| **3** | [`03-manifolds-torus-and-saddle`](../../demo/series/03-manifolds-torus-and-saddle/index.html) | `P4` (`R4`), `P5` (`R5`) | Parametric torus `smoothness` flow with zoom/orbit, followed by hyperbolic saddle (`z = x² - y²`) descent. |
| **4** | [`04-creasing-and-fold-entropy`](../../demo/series/04-creasing-and-fold-entropy/index.html) | `P4`, `P5` (`R5`) | `max-fold` creasing, live `Minimize → Maximize` sign flip, and Gaussian-KDE `entropy` full-spectrum rainbow. |
| **5** | [`05-solver-dynamics-and-regularization`](../../demo/series/05-solver-dynamics-and-regularization/index.html) | `P6` (`R6`) | Contrasting `λ_rep = 0` vs. `λ_rep = 0.5`, live `lr`, `retri`, and `clip` tuning, and clean reset. |

---

## Reproducing & Upgrading the Series

Run from `experiments/dihedral/e2e/`:

```bash
# Fast HTML report refresh (preserves existing video.mp4, adds live config links & transcripts)
npm run demo:series:fast

# Full narrated video + subtitle + HTML report render
npm run demo:series
```
