# Dihedral Attractors

> **Sculpt 3D meshes by optimizing the fold angles between adjacent triangular faces — steering random point clouds on planes, spheres, tori, and saddles into uniform polyhedra, sharp ridges, and curvature-defined attractors.**

---

## What You're Seeing (Quick Visual Guide)

- **Wireframe triangles:** A live 2D [Delaunay triangulation](../../glossary/index.html) lifted onto the selected manifold and periodically re-knitted as vertices move.
- **Vertices (colored dots):** Movable points constrained to the active surface (`Plane`, `Sphere`, `Torus`, or `Saddle`), updated in real time by TensorFlow.js automatic differentiation and Adam.
- **Colored interior edges:** Each edge shared by two triangles is colored by its **dihedral angle** $\phi \in [0, \pi]$ — from **red** ($\phi \to 0^\circ$) through **green** ($\phi \approx 90^\circ$) to **blue** ($\phi \to 180^\circ$).
- **Top HUD & Live Diagnostics:** Displays the current optimization `step`, total energy `E`, and mean dihedral angle `φ` (plus `[min°, max°]` range, edge/triangle counts, and active tensor count inside **⚙ Settings → Simulation → Live Diagnostics**).

---

## Try These First (3 Signature Recipes)

Open **⚙ Settings → Simulation → Presets** (shortcut `S`) and press **▶ Run** (`Space`):

| Recipe | Settings | What to Watch For |
| --- | --- | --- |
| **Uniform Sphere** | `Sphere`, `60` pts, `uniform-dihedral`, `Minimize`, `lr = 0.015`, `λ_dih = 1.5`, `λ_rep = 0.12` | Vertices organize across $S^2$ as the `[min°, max°]` dihedral bracket narrows toward uniform polyhedral folds. |
| **Torus Creases** | `Torus`, `70` pts, `max-fold`, `Maximize`, `lr = 0.012`, `λ_dih = 2.0`, `λ_rep = 0.08`, `retri = 8` | Sharp folded ridges emerge along the torus while pairwise repulsion prevents vertex collapse; orbit the 3D view to compare outer vs. inner curvature. |
| **Saddle Entropy** | `Saddle`, `55` pts, `entropy`, `Minimize`, `lr = 0.015`, `λ_dih = 1.8`, `λ_rep = 0.10` | Maximizes Gaussian-KDE fold entropy $\hat{H}(\{\phi\})$, spreading interior edges across a wide red–green–blue spectrum on the hyperbolic paraboloid $z = x^2 - y^2$. |

---

## How It Works (Intuition & Core Math)

**Dihedral Attractors** is **Rung 4** of the geometric-energy ladder (above pairwise forces, distance distributions, and triangle angles). For every interior edge $e$ shared by two triangles with face normals $\mathbf{n}_1$ and $\mathbf{n}_2$, the solver computes the differentiable dihedral angle:

$$\phi_e = \arccos\!\left(\operatorname{clip}\!\left(\frac{\mathbf{n}_1 \cdot \mathbf{n}_2}{\|\mathbf{n}_1\|_2\,\|\mathbf{n}_2\|_2 + 10^{-8}},\ -1 + 10^{-6},\ 1 - 10^{-6}\right)\right)$$

Vertices are stored in intrinsic manifold coordinates $\Theta \in \mathbb{R}^{k \times d_{\text{param}}}$, embedded into $\mathbb{R}^3$ via $\Phi_{\mathcal{M}}(\Theta)$, and evolved by minimizing a signed dihedral functional $g(\{\phi_e\})$ plus a softened inverse-square repulsion term:

$$E_{\text{total}}(\Theta) = s\,\lambda_{\text{dih}}\,g(\{\phi_e\}) + \frac{\lambda_{\text{rep}}}{k^2}\sum_{i \neq j}\frac{1}{\|\mathbf{x}_i - \mathbf{x}_j\|_2^2 + 10^{-3}}$$

where $s = +1$ for **Minimize** and $s = -1$ for **Maximize**. Every animation frame executes 3 Adam steps with global $L_2$ gradient norm clipping, re-running Bowyer–Watson Delaunay triangulation every `Re-triangulate` steps to keep mesh connectivity aligned with moving vertices.

- For plain-language intuition, visual/control decoders, and 5 hands-on browser labs, read the [Background & Learning Guide](./docs/education/01-background.md).
- For complete equations, manifold embeddings, parameter defaults, complexity bounds, and code-to-theory notes, read [Algorithm & Math](./docs/algorithm-and-math.md).

---

## Documentation & Exploration Map

| Resource | Depth | Description |
| --- | --- | --- |
| [Background & Learning Guide](./docs/education/01-background.md) | Layer 1 (5–15 min) | Folding-polyhedron intuition, Visual Vocabulary, Control Panel Decoder, and 5 Predict → Observe → Explain browser labs. |
| [Narrated Demo Video Series](./demo/series/index.html) | Layer 1 (Video) | Five narrated walkthrough episodes covering flatness, uniform polyhedra, torus/saddle manifolds, creasing/entropy, and solver dynamics. |
| [Algorithm & Math](./docs/algorithm-and-math.md) | Layer 2 (15–45 min) | Code-grounded formal math, manifold embeddings, complete parameter/default table, pseudocode, and discrepancy audit. |
| [Mathematical Glossary](../../glossary/index.html) | Reference | Site-wide definitions of dihedral angles, Delaunay triangulation, discrete curvature, and gradient descent. |

---

## Running Locally

Serve the `Math/` directory over HTTP (required for ES modules) and open the experiment in a browser:

```bash
cd Math
npx serve .
# Open http://localhost:3000/experiments/dihedral/
```

To run the automated Playwright demo suite:

```bash
cd Math/experiments/dihedral/e2e
npm install
npx playwright test
```
