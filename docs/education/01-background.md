# Background & Learning Guide — Dihedral Attractors

> **Prerequisites:** Everyday spatial intuition (folding paper, triangles, angles) and basic familiarity with "going downhill" (gradient descent). Every mathematical term is introduced inline and linked to the [Mathematical Glossary](../../../../glossary/index.html).

---

## 1. The Mental Model: Folding and Unfolding a Polyhedron

Imagine you have a flexible origami shell made of flat triangular panels hinged along every shared edge. Now imagine you can tune a single "taste" — a rule that scores how happy the shell is with the **fold angles** along all of its hinges:

- Maybe the shell wants every hinge to be as **uniform** as possible, like a geodesic dome or a Platonic solid.
- Maybe it wants to **crease sharply**, concentrating folds into dramatic ridges.
- Maybe it wants maximum **variety** of fold angles — a deliberately irregular, crinkled landscape.

In **Dihedral Attractors**, you do not bend the hinges by hand. Instead, you scatter a cloud of vertices onto a surface — a flat **Plane**, a **Sphere**, a **Torus**, or a hyperbolic **Saddle** — connect them into triangles with a [Delaunay triangulation](../../../../glossary/index.html), and let an optimizer slide the vertices along the surface to lower the total fold energy. As the vertices migrate, the mesh periodically re-knits its triangles so the connectivity stays clean, and the shape flows toward an **attractor**: a resting geometry shaped by curvature.

### What Makes This Unconventional

Most particle-packing demos (such as the classic Thomson problem on a sphere) only care about **pairwise distances** between points. This lab climbs to **Rung 4** of the geometric-energy ladder:

1. **Rung 1 — Pairwise forces:** Points push or pull based on distance alone.
2. **Rung 2 — Distance distributions:** Reward diversity across all pairwise distances.
3. **Rung 3 — Triangle angles:** Score triplets of points by triangle shape.
4. **Rung 4 — Dihedral angles (this lab):** Score *quadruplets* of points — two adjacent triangles sharing an edge — by the angle $\phi$ between their face normals.

Because dihedral angles are how [discrete differential geometry](../../../../glossary/index.html) measures **bending and curvature**, optimizing directly over $\phi$ lets you steer a point cloud straight toward curvature-defined shapes.

---

## 2. Gentle Math: What Is a Dihedral Angle?

Take any interior edge shared by two triangles, $T_1$ and $T_2$. Each triangle defines a perpendicular **face normal** vector, $\mathbf{n}_1$ and $\mathbf{n}_2$, computed from the cross product of two of its edges. The **dihedral angle** $\phi \in [0, \pi]$ at that hinge is the angle between those two normals:

$$\cos\phi = \frac{\mathbf{n}_1 \cdot \mathbf{n}_2}{\|\mathbf{n}_1\|\,\|\mathbf{n}_2\|}, \qquad \phi = \arccos(\cos\phi)$$

- When $\phi$ is near $0$ ($0^\circ$), the two normals point in nearly the same direction (the edge is colored **red** in the live canvas).
- When $\phi$ is near $\pi/2$ ($90^\circ$), the two faces meet at a right angle (colored **green**).
- When $\phi$ is near $\pi$ ($180^\circ$), the two normals point in opposite directions (colored **blue**).

The solver sums a chosen functional $g(\phi)$ over all $E$ interior edges and adds a gentle **pairwise repulsion** term so vertices never collapse onto the same point:

$$E_{\text{total}} = \pm\,\lambda_{\text{dih}} \, g(\{\phi_e\}) + \lambda_{\text{rep}} \cdot \frac{1}{k^2}\sum_{i \neq j}\frac{1}{\|\mathbf{x}_i - \mathbf{x}_j\|^2 + 10^{-3}}$$

At every step, TensorFlow.js computes the exact gradient of $E_{\text{total}}$ with respect to every vertex's surface coordinates and nudges the vertices downhill (with **Adam**). For the exact equations, numerical clamps, and edge-case notes, see [Algorithm & Math](../algorithm-and-math.md).

---

## 3. Visual Vocabulary ("What Am I Looking At?")

| Visual Element | Meaning | What Changes to Watch For |
| --- | --- | --- |
| **Thin wireframe triangles** | Current 2D Delaunay triangulation lifted onto the 3D manifold | Sudden edge flips every `Re-triangulate` steps as vertices slide past one another |
| **Colored vertices (dots)** | The $k$ movable points constrained to the chosen manifold | Even spacing when repulsion dominates vs. clustering into ridges or bands when dihedral energy dominates |
| **Interior edge color (red → green → blue)** | Live dihedral angle $\phi \in [0, \pi]$ mapped to hue `0°` (red, $\phi \to 0$) through `110°` (green, $\phi \approx \pi/2$) to `220°` (blue, $\phi \to \pi$) | All edges converging to one uniform hue (`uniform`), splitting into high-contrast red/blue creases (`max-fold`), or spanning the full rainbow (`entropy`) |
| **Top HUD Telemetry** (`step · E · φ`) | Live step count, total energy $E_{\text{total}}$, and mean dihedral angle $\bar{\phi}$ in degrees | Smooth energy descent toward a plateau, or sawtooth spikes whenever a re-triangulation flips edges |
| **Live Diagnostics readout** (`Simulation → Live Diagnostics`) | Full multi-line telemetry: `step`, `energy`, interior `edges`, `tris`, `φ mean [min°, max°]`, and active WebGL/JS `tensors` | Narrowing `[min°, max°]` bracket under `uniform-dihedral` vs. widening bracket under `entropy` |

---

## 4. Control Panel Decoder

Open the **⚙ Settings** popup (shortcut `S` or `,`) to explore the three tabs:

### Tab 1 — `Simulation`

| Section | Control Label | Low Setting | High Setting |
| --- | --- | --- | --- |
| **Presets** | `Flat Plane`, `Uniform Sphere`, `Torus Creases`, `Saddle Entropy` | One-click curated starting configurations | — |
| **★ Favorites** | Save / recall custom configs | Snapshot your favorite parameter combinations locally | — |
| **Domain & Objective** | **Points** (`4`–`200`, default `40`) | Coarse, blocky polyhedron (great for Platonic-like shapes at $k = 12$) | Dense, smooth-looking mesh; slower `entropy` and repulsion steps |
| **Domain & Objective** | **Manifold** (`Plane`, `Sphere`, `Torus`, `Saddle`) | `Plane` (2D flat reference; dihedral gradient vanishes so only repulsion acts) | Curved 3D surfaces where dihedral angles respond strongly to vertex motion |
| **Domain & Objective** | **Functional g(φ)** | `flatness`, `uniform-dihedral`, `max-fold`, `smoothness`, `entropy` | Chooses which fold pattern the energy rewards |
| **Domain & Objective** | **Extremize** (`Minimize` / `Maximize`) | `Minimize`: descends $g(\phi)$ | `Maximize`: negates $E_{\text{dih}}$ (while keeping repulsion repulsive) to seek opposite-extreme fold structures |
| **Optimizer & Weights** | **Learn rate** (`0.001`–`0.200`, default `0.010`) | Slow, calm convergence | Fast motion; too high causes jitter and chaotic edge-flipping |
| **Optimizer & Weights** | **λ dihedral** (`0.0`–`10.0`, default `1.0`) | `0.0` turns off dihedral forces (pure Thomson-like repulsion) | Dihedral curvature forces dominate; sharper creases and stronger clustering |
| **Optimizer & Weights** | **λ repulsion** (`0.00`–`1.00`, default `0.10`) | `0.00` lets vertices clump or collapse into degenerate slivers | Strong even spacing across the manifold, resisting fold-driven clustering |
| **Triangulation & Stability** | **Re-triangulate** (`1`–`60`, default `10`) | `1`: re-knits Delaunay every step (responsive, but frequent topology jumps) | `60`: holds mesh connectivity frozen longer, allowing deep stretching before flips |
| **Triangulation & Stability** | **Grad clip** (`0.1`–`10.0`, default `1.0`) | Strict cap on step size — tames violent gradient spikes near folded edges | Lets large gradients pass unclipped — faster escape, higher risk of overshoot |
| **Live Diagnostics** | Readout (`#hud`) | Displays `step`, `energy`, `edges`, `tris`, `φ mean [min, max]`, and `tensors` | — |

### Tab 2 — `Visuals`

- **Overlays & Camera → Show mesh triangles:** Toggles the thin wireframe triangle outlines.
- **Overlays & Camera → Show vertices:** Toggles the vertex dots.
- **Overlays & Camera → Color edges by φ:** Toggles the red-to-blue dihedral angle color map on interior edges.
- **Overlays & Camera → ⌖ Reset Camera View:** Snaps the 3D orthographic camera back to its default orbit angle and zoom.
- **Color Theme:** Switches the light/dark visual palette.

### Tab 3 — `About`

- **Overview:** Quick summary of the Rung 4 dihedral-energy idea.
- **Controls & Shortcuts:** Drag to orbit (3D), scroll/pinch to zoom, `Space` to run/pause, `S`/`,` for settings, `H` for clean HUD, `Ctrl/⌘+V` to paste shared JSON/links, double-click any slider to reset it.
- **Further Reading:** Direct links to the Companion Page, this Background & Learning Guide, the Narrated Demo Video Series, and the Mathematical Glossary.

---

## 5. Hands-On Browser Labs (Predict → Observe → Explain)

Open the live experiment (`index.html`), expand **⚙ Settings**, and work through these five guided labs.

### Lab 1 — Pure Repulsion vs. Dihedral Sculpting on the Sphere

1. **Setup:** Select the **Uniform Sphere** preset (`Sphere`, `60` points, `uniform-dihedral`, `Minimize`). Set **λ dihedral** to `0.0` and keep **λ repulsion** at `0.12`. Click **↺ Reset**, then **▶ Run** for ~150 steps.
2. **Predict:** With dihedral energy turned off, what will the edge colors and vertex spacing look like? Now predict what will change when you raise **λ dihedral** to `1.5`.
3. **Observe:** At `λ dihedral = 0.0`, vertices spread evenly across the sphere (a classic Thomson-like packing), while edge hues stay mixed. Now slide **λ dihedral** up to `1.5` and watch for another ~200 steps while orbiting the sphere. Watch the `[min°, max°]` bracket in **Live Diagnostics**.
4. **Explain:** Repulsion enforces uniform *distances*, whereas `uniform-dihedral` minimizes the variance $\frac{1}{E}\sum(\phi_e - \bar{\phi})^2$ of *fold angles*. Combining both pushes the triangulation toward more consistent dihedral angles without letting vertices pile up.

### Lab 2 — Why the Flat Plane Ignores Dihedral Angles

1. **Setup:** Click **↺ Defaults** (or pick the **Flat Plane** preset: `Plane`, `40` points, `flatness`, `Minimize`). Click **▶ Run** for ~120 steps.
2. **Predict:** On a 2D flat sheet, can sliding points sideways in $(x, y)$ bend a triangle out of the plane? What will happen to the red and blue edge colors?
3. **Observe:** Points spread smoothly outward under repulsion, yet every interior edge stays strictly red ($\approx 0^\circ$) or strictly blue ($\approx 180^\circ$), and switching **Functional g(φ)** barely changes the motion.
4. **Explain:** On the plane $z = 0$, every face normal points purely along $\pm\hat{\mathbf{z}}$. Because moving $(x, y)$ never tilts a normal out of the $z$-axis, $\nabla E_{\text{dih}} = 0$. The red vs. blue edges are a neat window into Delaunay triangle winding: adjacent triangles with the same orientation give $\phi = 0^\circ$ (red), while opposite orientation gives $\phi = 180^\circ$ (blue).

### Lab 3 — Flipping the Sign: Smoothness vs. Creasing on the Torus

1. **Setup:** Select the **Torus Creases** preset (`Torus`, `70` points, `max-fold`, `Maximize`, `λ dihedral = 2.0`, `λ repulsion = 0.08`, `Re-triangulate = 8`). Click **▶ Run** for ~200 steps and orbit the torus so you can see both the outer equator and the inner hole.
2. **Predict:** How will the mesh react if you flip **Extremize** from `Maximize` to `Minimize` mid-run without resetting?
3. **Observe:** Under `Maximize`, vertices bunch along sharp folded bands and the energy drops steadily as blue/red contrast intensifies. Flip **Extremize** to `Minimize` and watch for ~150 steps: the sharp creases relax and the edge colors shift noticeably.
4. **Explain:** Negating $E_{\text{dih}}$ reverses the objective on every hinge while leaving $E_{\text{rep}}$ repulsive. Because a torus has positive Gaussian curvature on its outer rim and negative curvature on its inner ring, the mesh reorganizes its folds differently in the two regions.

### Lab 4 — Sculpting Fold Diversity on a Hyperbolic Saddle

1. **Setup:** Select the **Saddle Entropy** preset (`Saddle`, `55` points, `entropy`, `Minimize`, `λ dihedral = 1.8`). Open **Live Diagnostics** and click **▶ Run** for ~200 steps.
2. **Predict:** Because `entropy` returns $-\hat{H}(\{\phi\})$, **Minimize** pushes the distribution of dihedral angles to be as *spread out* as possible. What should happen to the `[min°, max°]` span and the mix of red, green, and blue edges?
3. **Observe:** The saddle displays a vivid rainbow of hues across its negatively curved surface, with a wide `[min°, max°]` angle range. Now switch **Functional g(φ)** to `uniform-dihedral` (keeping `Minimize`) and let it run ~150 steps: watch the rainbow compress toward a narrower band of hues.
4. **Explain:** The Gaussian KDE entropy functional penalizes angle collisions ($|\phi_i - \phi_j| \lesssim 0.15\text{ rad}$), actively pushing pairs of hinges to adopt distinct fold angles. Switching to `uniform-dihedral` reverses that pressure and pulls all hinges toward the mean $\bar{\phi}$.

### Lab 5 — Topology Shocks and Gradient Clipping

1. **Setup:** Pick **Uniform Sphere**, set **Learn rate** to `0.060`, **Re-triangulate** to `1`, and **Grad clip** to `10.0`. Click **↺ Reset** and **▶ Run** for ~150 steps while watching the `E` readout in the top HUD.
2. **Predict:** Re-triangulating on *every single step* with a high learning rate and almost no gradient clipping — will energy descend smoothly or bounce?
3. **Observe:** Energy jumps erratically as edges flip back and forth and vertices jitter. Now lower **Grad clip** to `0.5`, raise **Re-triangulate** to `15`, and drop **Learn rate** to `0.012`: the mesh immediately calms down and settles smoothly.
4. **Explain:** Delaunay re-triangulation changes the discrete mesh connectivity instantaneously, which invalidates Adam's accumulated momentum for flipped edges. Giving the optimizer several steps per triangulation (`Re-triangulate` $\approx 8$–`15`) and clipping global gradient norms (`Grad clip` $\approx 0.5$–`1.5`) keeps the continuous–discrete hybrid loop stable.

---

## 6. Where to Go Next

- **Full Formal Spec:** Read [Algorithm & Math](../algorithm-and-math.md) for every equation, numerical clamp, complexity bound, and code-to-theory mapping.
- **Narrated Walkthroughs:** Watch the 5-episode [Demo Video Series](../../demo/series/index.html) covering flatness, uniform polyhedra, torus/saddle manifolds, creasing/entropy, and solver dynamics.
- **Terminology Reference:** Browse the [Mathematical Glossary](../../../../glossary/index.html) for definitions of *dihedral angle*, *Delaunay triangulation*, *Gaussian curvature*, and *gradient descent*.
