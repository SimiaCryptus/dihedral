# Dihedral Attractors: Phenomena Catalog

> **Purpose:** Field guide linking each empirically confirmed curvature-optimization phenomenon (`P1`–`P6`) to its recipe (`R1`–`R6`), clickable live 3D launch URL, quantitative signature, and geometric mechanism.

---

## P1 — Flat Plane Dihedral Null (`R1-plane-flatness-null`)

- **Launch Live:** [Open R1 in Dihedral Attractors](../../index.html?autoplay=1&warmup=80)
- **Regime:** `planar-null` (`manifold=plane`, `n=40`, `fn=flatness`)
- **Quantitative Signature:** `99` interior edges, `E: 4.055 → 2.424`, `φ mean = 138.14°`, `std = 75.95°`, `span = 179.84°`.
- **What You See:** Vertices drift gently outward into an evenly spaced 2D sheet, while every interior edge remains strictly bright red ($\approx 0^\circ$) or bright blue ($\approx 180^\circ$).
- **Mechanism:** Because all points lie on $z = 0$, every face normal points strictly along $\pm\hat{\mathbf{z}}$. Sliding $(x, y)$ cannot tilt a normal out of the plane, so $\nabla E_{\text{dih}} = 0$ and only pairwise repulsion acts.

---

## P2 — 12-Vertex Uniform Polyhedral Attractor (`R2-sphere-icosahedral-12`)

- **Launch Live:** [Open R2 in Dihedral Attractors](../../index.html?autoplay=1&warmup=80#m=sphere&n=12&fn=uniform&lr=0.02&ldih=1.5&lrep=0.12)
- **Regime:** `polyhedral-uniform` (`sphere`, `n=12`, `uniform`, `lr=0.02`)
- **Quantitative Signature:** `19` interior edges, `E: 1.262 → 0.466`, `φ = 104.99° ± 28.08°`, `span = 85.22°`.
- **What You See:** Twelve spherical vertices self-organize into a balanced, icosahedron-like shell whose interior hinges converge toward a narrow band of green-cyan hues.
- **Mechanism:** Minimizing dihedral variance $\text{Var}(\phi)$ directly rewards equal fold angles across every hinge, steering spherical point clouds toward regular polyhedral symmetry.

---

## P3 — Geodesic Uniform Sphere (`R3-sphere-uniform-60`)

- **Launch Live:** [Open R3 in Dihedral Attractors](../../index.html?autoplay=1&warmup=80#m=sphere&n=60&fn=uniform&lr=0.015&ldih=1.5&lrep=0.12)
- **Regime:** `geodesic-uniform` (`sphere`, `n=60`, `uniform`)
- **Quantitative Signature:** `147` interior edges, `E: 2.236 → 1.144` (`-48.8%`), `φ = 104.87° ± 46.00°`.
- **What You See:** A dense 60-vertex spherical shell settles into evenly faceted geodesic patches as repulsion prevents vertex clumping and `uniform` homogenizes local bending.
- **Mechanism:** Coupling Rung 4 dihedral variance with Rung 1 pairwise repulsion balances angular regularity with uniform spherical coverage.

---

## P4 — Mixed-Curvature Torus Creasing (`R4-torus-creases-maxfold`)

- **Launch Live:** [Open R4 in Dihedral Attractors](../../index.html?autoplay=1&warmup=80#m=torus&n=70&fn=maxfold&dir=max&lr=0.012&ldih=2&lrep=0.08&retri=8)
- **Regime:** `mixed-curvature-creasing` (`torus`, `n=70`, `maxfold`, `dir=max`)
- **Quantitative Signature:** `187` interior edges, `E: -0.329 → -0.864`, `φ = 125.55° ± 45.56°`.
- **What You See:** Vertices migrate in parameter space $(u, v)$ to form contrasting folded bands along the positively curved outer equator and negatively curved inner hole.
- **Mechanism:** Negating `maxfold` (`dir=max`) reverses the dihedral gradient while keeping pairwise repulsion repulsive; periodic re-triangulation (`retri=8`) updates connectivity cleanly as points glide around the ring.

---

## P5 — Maximum-Entropy Saddle Rainbow (`R5-saddle-fold-entropy`)

- **Launch Live:** [Open R5 in Dihedral Attractors](../../index.html?autoplay=1&warmup=80#m=saddle&n=55&fn=entropy&lr=0.015&ldih=1.8)
- **Regime:** `maximum-entropy-curvature` (`saddle`, `n=55`, `entropy`)
- **Quantitative Signature:** `142` interior edges, `E: -1.601 → -2.944`, `φ = 112.73° ± 69.08°`, `span = 179.53°`.
- **What You See:** Across the hyperbolic paraboloid $z = x^2 - y^2$, interior hinges bloom into a full red-green-blue spectrum rather than collapsing to a single hue.
- **Mechanism:** Minimizing $-\hat{H}(\{\phi\})$ via a differentiable Gaussian KDE ($\sigma = 0.15\text{ rad}$) repels pairs of hinges from adopting the same fold angle, maximizing structural curvature diversity.

---

## P6 — Unrepelled Max-Fold Collapse (`R6-sphere-unrepelled-collapse`)

- **Launch Live:** [Open R6 in Dihedral Attractors](../../index.html?autoplay=1&warmup=80#m=sphere&n=36&fn=maxfold&lr=0.03&ldih=2&lrep=0&retri=1&clip=5)
- **Regime:** `unregularized-edge-case` (`sphere`, `n=36`, `maxfold`, `lrep=0`, `retri=1`, `clip=5`)
- **Quantitative Signature:** `87` interior edges, `E: 0.380 → -0.294`, `φ mean = 77.91°` (sharply folded).
- **What You See:** Without pairwise repulsion and with per-step Delaunay re-triangulation, vertices crowd together into sharp red-tinted creases with jittery topology jumps.
- **Mechanism:** Eliminating `λ_rep` removes the short-range barrier against vertex coalescence, while `retri=1` invalidates Adam's momentum on every flipped edge — illustrating the role of regularization in hybrid continuous–discrete mesh optimization.
