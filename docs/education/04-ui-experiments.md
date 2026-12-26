# Dihedral Attractors: Hands-On UI Experiments

> **Purpose:** Four structured **Predict → Observe → Explain → Go Further** browser labs with one-click starting configurations from [`recipes.json`](recipes.json).

---

## Experiment 1 — Why the Flat Plane Ignores Dihedral Energy

- **Start Lab:** [Launch R1 (Flat Plane)](../../index.html?autoplay=1&warmup=80)
- **Predict:** On the flat 2D plane ($z = 0$), can optimizing `flatness` or `entropy` bend any triangle out of the plane?
- **Observe:** Open **Settings → Simulation → Live Diagnostics**. Notice all edges stay strictly red (`~0°`) or blue (`~180°`) and switching **Functional g(φ)** leaves vertex motion unchanged.
- **Explain:** All planar face normals point along $\pm\hat{\mathbf{z}}$, so $\nabla E_{\text{dih}} \equiv 0$; only pairwise repulsion moves vertices.
- **Go Further:** Switch **Manifold** to `Sphere` and watch dihedral forces immediately awaken in 3D.

---

## Experiment 2 — Sculpting a 12-Vertex Uniform Polyhedron

- **Start Lab:** [Launch R2 (12-Vertex Uniform Sphere)](../../index.html?autoplay=1&warmup=80#m=sphere&n=12&fn=uniform&lr=0.02&ldih=1.5&lrep=0.12) | [Compare R3 (60-Vertex Sphere)](../../index.html?autoplay=1&warmup=80#m=sphere&n=60&fn=uniform&lr=0.015&ldih=1.5&lrep=0.12)
- **Predict:** With 12 vertices on a sphere (matching an icosahedron), how tightly will `uniform-dihedral` compress the `[min°, max°]` fold bracket?
- **Observe:** Drag the canvas to orbit the 12-vertex shell and check **Live Diagnostics**: energy drops smoothly from `1.26` to `0.47` while interior edge hues converge toward uniform green-cyan (`span ~85°`).
- **Explain:** Minimizing dihedral variance pulls all hinges toward their shared mean, guiding spherical vertices toward regular polyhedral geometry.
- **Go Further:** Compare with `R3` (`60` points) and toggle **λ dihedral** to `0.0` to contrast pure Thomson distance repulsion against Rung 4 dihedral uniformity.

---

## Experiment 3 — Sign Flipping & Curvature Diversity

- **Start Lab:** [Launch R4 (Torus Creases)](../../index.html?autoplay=1&warmup=80#m=torus&n=70&fn=maxfold&dir=max&lr=0.012&ldih=2&lrep=0.08&retri=8) | [Launch R5 (Saddle Entropy)](../../index.html?autoplay=1&warmup=80#m=saddle&n=55&fn=entropy&lr=0.015&ldih=1.8)
- **Predict:** What happens on `R4` if you flip **Extremize** from `Maximize` to `Minimize` mid-run? And how does `R5` (`entropy`) compare to `uniform` on the same saddle?
- **Observe:** Flipping `Maximize → Minimize` on the torus immediately reverses the crease objective. On `R5`, the saddle lights up in a full red–green–blue rainbow (`std ~69°`); switching **Functional** to `uniform` compresses that rainbow toward one hue.
- **Explain:** `dir=max` negates only $E_{\text{dih}}$ while keeping repulsion stabilizing; Gaussian-KDE `entropy` penalizes duplicate fold angles.
- **Go Further:** Toggle **Show mesh triangles** and **Color edges by φ** under **Visuals** to inspect the raw fold-angle graph.

---

## Experiment 4 — Taming Topology Shocks & Unrepelled Collapse

- **Start Lab:** [Launch R6 (Unrepelled Collapse)](../../index.html?autoplay=1&warmup=80#m=sphere&n=36&fn=maxfold&lr=0.03&ldih=2&lrep=0&retri=1&clip=5)
- **Predict:** With `λ repulsion = 0`, `Re-triangulate = 1`, and `Grad clip = 5.0`, will the spherical mesh settle calmly or jitter into sharp creases?
- **Observe:** Watch `E` bounce as edges flip every step and vertices crowd into sharp red folds (`φ mean ~78°`). Now raise **λ repulsion** to `0.15`, **Re-triangulate** to `12`, and lower **Grad clip** to `0.8`.
- **Explain:** Repulsion prevents degenerate slivers, while giving Adam multiple steps between Delaunay re-triangulations plus tight gradient clipping stabilizes the hybrid continuous–discrete loop.
- **Go Further:** Click **↺ Reset** after stabilizing to compare fresh convergence from a clean random seed.
