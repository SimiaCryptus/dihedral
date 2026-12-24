# Algorithm and Mathematical Formulation — Dihedral Attractors

> **Scope:** Complete, code-grounded technical specification for `Math/experiments/dihedral/`. Every equation, parameter default, numerical guard, and discrepancy below is verified directly against `main.js`, `dihedral.js`, `manifolds.js`, `triangulation.js`, and `renderer.js`.

---

## 1. System Overview

**Dihedral Attractors (Rung 4)** optimizes a differentiable geometric energy over $k$ vertices constrained to an embedded 2D or 3D manifold $\mathcal{M} \subset \mathbb{R}^3$. Vertices are stored in intrinsic coordinates $\Theta \in \mathbb{R}^{k \times d_{\text{param}}}$, lifted to $\mathbb{R}^3$ via a smooth embedding $\Phi_{\mathcal{M}}$, and connected into a triangle mesh $\mathcal{T}$ via periodic 2D Delaunay triangulation (`Bowyer–Watson`). Holding the mesh topology fixed between re-triangulations, the solver computes automatic-differentiation gradients of a weighted dihedral-angle functional plus a softened pairwise repulsion term using TensorFlow.js (`tf.variableGrads`), applies global $L_2$ gradient clipping, and updates $\Theta$ with Adam.

```mermaid
flowchart LR
    A["Intrinsic params Θ [k, d]"] --> B["Manifold embed Φ(Θ) → X [k, 3]"]
    B --> C["Every retri steps: project & Bowyer-Watson Delaunay → (T, E_int)"]
    B --> D["Face normals n_m & interior dihedral angles φ_e"]
    C --> D
    D --> E["E_total = s·λ_dih·g({φ_e}) + E_rep(X)"]
    E --> F["tf.variableGrads → global L2 clip → Adam update"]
    F --> A
```

---

## 2. Manifold Embeddings and Initialization

Vertex parameters live in `state.points` (`main.js` → `resetPoints()`), a trainable `tf.variable` of shape $[k, d_{\text{param}}]$. Each manifold in `manifolds.js` → `MANIFOLDS` defines an embedding $\Phi_{\mathcal{M}} : \mathbb{R}^{k \times d_{\text{param}}} \to \mathbb{R}^{k \times 3}$ and a random initializer `seed(k)` backed by unseeded `Math.random()`.

### 2.1 Plane (`plane`, $d_{\text{param}} = 2$, `is2D = true`)

$$\Phi_{\text{plane}}(u_i, v_i) = (u_i,\ v_i,\ 0)$$

- **Initialization (`MANIFOLDS.plane.seed`):** $u_i, v_i \sim \mathcal{U}(-0.9, 0.9)$.

### 2.2 Unit Sphere (`sphere`, $d_{\text{param}} = 3$, `is2D = false`)

$$\Phi_{\text{sphere}}(\mathbf{p}_i) = \frac{\mathbf{p}_i}{\|\mathbf{p}_i\|_2 + \epsilon_{\text{norm}}}, \qquad \epsilon_{\text{norm}} = 10^{-8}$$

- **Initialization (`MANIFOLDS.sphere.seed`):** Draws $\mathbf{p}_i \sim \mathcal{U}([-1, 1]^3)$ and normalizes by $\|\mathbf{p}_i\|_2$ (falling back to $1$ if zero). Because draws come from a cube rather than a 3D Gaussian, initial points have a mild density bias toward the eight cube-corner octant directions.
- **Implicit projection:** `state.points` is never explicitly re-normalized after Adam updates; radial drift is absorbed by $\Phi_{\text{sphere}}$, though very small or very large $\|\mathbf{p}_i\|_2$ rescales the effective angular step size.

### 2.3 Torus (`torus`, $d_{\text{param}} = 2$, `is2D = false`, $R = 1.0$, $r = 0.4$)

Let $\tilde{u}_i = 2\pi u_i$ and $\tilde{v}_i = 2\pi v_i$:

$$\Phi_{\text{torus}}(u_i, v_i) = \Big((R + r\cos\tilde{v}_i)\cos\tilde{u}_i,\ (R + r\cos\tilde{v}_i)\sin\tilde{u}_i,\ r\sin\tilde{v}_i\Big)$$

- **Initialization (`MANIFOLDS.torus.seed`):** $u_i, v_i \sim \mathcal{U}(0, 1)$.
- **Periodicity note:** Parameters $(u_i, v_i)$ are unconstrained in $\mathbb{R}^2$ during optimization; $\Phi_{\text{torus}}$ wraps smoothly via $\sin/\cos$, whereas re-triangulation operates on the unwrapped $(u_i, v_i)$ coordinates (see Section 3).

### 2.4 Hyperbolic Saddle (`saddle`, $d_{\text{param}} = 2$, `is2D = false`)

$$\Phi_{\text{saddle}}(x_i, y_i) = \left(x_i,\ y_i,\ x_i^2 - y_i^2\right)$$

- **Initialization (`MANIFOLDS.saddle.seed`):** $x_i, y_i \sim \mathcal{U}(-0.9, 0.9)$.
- **Unbounded domain:** Because there is no boundary confinement, repulsion can push vertices outward where $|z_i| = |x_i^2 - y_i^2|$ grows quadratically.

---

## 3. Projection and Periodic Delaunay Re-Triangulation

Every `retri` steps (`main.js` → `loop()`, `retriangulate()`), the current point cloud is mapped to a 2D point set $\{\mathbf{q}_i\}_{i=1}^k \subset \mathbb{R}^2$ and triangulated with Bowyer–Watson Delaunay (`triangulation.js` → `delaunay2D()`).

### 3.1 2D Projection Rule (`main.js` → `retriangulate()`, `projectFor2D()`)

- **Plane:** $\mathbf{q}_i = (x_i, y_i)$ from $\Phi_{\text{plane}}(\Theta)$.
- **Sphere:** Stereographic-like projection from $(0, 0, 1.6)$:

  $$\mathbf{q}_i = \left(\frac{x_i}{1.6 - z_i},\ \frac{y_i}{1.6 - z_i}\right)$$

  Because $|z_i| \le 1$, the denominator satisfies $1.6 - z_i \in [0.6, 2.6]$, preventing polar singularities while leaving a seam around the north pole ($z \approx 1$) where the convex hull of $\mathbf{q}$ is open.

- **Torus and Saddle:** Triangulated directly in parameter space $\mathbf{q}_i = (\Theta_{i,0}, \Theta_{i,1})$ without calling `projectFor2D()`.

### 3.2 Bowyer–Watson Algorithm (`triangulation.js` → `delaunay2D()`)

1. Construct a bounding super-triangle with half-scale $d_{\max} = 10 \max(\Delta x, \Delta y)$ centered at the midpoint $(\bar{x}, \bar{y})$.
2. Insert points $\mathbf{q}_1, \dots, \mathbf{q}_k$ incrementally. For each point, mark every triangle whose circumcircle (`circumcircle()`) satisfies $\|\mathbf{q}_i - \mathbf{c}\|_2^2 \le r^2 + 10^{-9}$ (skipping degenerate triangles with $|d| < 10^{-12}$).
3. Extract boundary edges of the resulting polygonal cavity (edges with occurrence count $1$ among bad triangles) and re-triangulate the cavity by connecting each boundary edge $(u, v)$ to $i$.
4. Discard all triangles sharing a super-triangle vertex.
5. Build the undirected edge-to-triangle incidence map. Retain only **interior edges** shared by exactly two triangles:

$$\mathcal{E}_{\text{int}} = \left\{\, e = (a, b, t_1, t_2) \;\middle|\; |\{t \in \mathcal{T} : (a,b) \subset t\}| = 2 \,\right\}$$

6. Upload $\mathcal{T}$ (`state.triTensor` of shape $[M, 3]$) and $(t_1, t_2)$ (`state.edgeT1`, `state.edgeT2` of shape $[E]$) as `int32` tensors.

---

## 4. Dihedral Angles and Energy Functionals

All energy computations are implemented as differentiable TensorFlow.js ops in `dihedral.js`.

### 4.1 Face Normals and Dihedral Angles (`dihedral.js` → `faceNormals()`, `dihedralAngles()`)

For each triangle $T_m = (i, j, \ell) \in \mathcal{T}$ with embedded vertices $\mathbf{x}_i, \mathbf{x}_j, \mathbf{x}_\ell \in \mathbb{R}^3$, the unnormalized face normal is:

$$\mathbf{n}_m = (\mathbf{x}_j - \mathbf{x}_i) \times (\mathbf{x}_\ell - \mathbf{x}_i)$$

For each interior edge $e \in \mathcal{E}_{\text{int}}$ incident to triangles $t_1$ and $t_2$:

$$\cos\phi_e = \operatorname{clip}\!\left(\frac{\mathbf{n}_{t_1} \cdot \mathbf{n}_{t_2}}{\|\mathbf{n}_{t_1}\|_2 \, \|\mathbf{n}_{t_2}\|_2 + \epsilon_{\text{norm}}},\ -1 + \epsilon_{\text{clip}},\ 1 - \epsilon_{\text{clip}}\right)$$

$$\phi_e = \arccos(\cos\phi_e) \in (0, \pi)$$

with $\epsilon_{\text{norm}} = 10^{-8}$ and $\epsilon_{\text{clip}} = 10^{-6}$. Clipping keeps the derivative $\frac{d}{du}\arccos(u) = -(1 - u^2)^{-1/2}$ finite (bounded by $\approx 707.1$) near $\cos\phi_e = \pm 1$.

### 4.2 Dihedral Functionals (`dihedral.js` → `FUNCTIONALS`)

Let $E = |\mathcal{E}_{\text{int}}|$ and $\bar{\phi} = \frac{1}{E}\sum_{e=1}^E \phi_e$. Each functional $g(\{\phi_e\})$ returns a scalar energy designed for minimization:

| Key | UI Label | Formula $g(\{\phi_e\})$ | Code Location |
| --- | --- | --- | --- |
| `flatness` | `flatness — (φ−π)²` | $\dfrac{1}{E}\displaystyle\sum_{e=1}^{E} (\phi_e - \pi)^2$ | `dihedral.js` → `FUNCTIONALS.flatness` |
| `uniform` | `uniform-dihedral — (φ−φ̄)²` | $\dfrac{1}{E}\displaystyle\sum_{e=1}^{E} (\phi_e - \bar{\phi})^2$ | `dihedral.js` → `FUNCTIONALS.uniform` |
| `maxfold` | `max-fold — −cos φ` | $-\dfrac{1}{E}\displaystyle\sum_{e=1}^{E} \cos\phi_e$ | `dihedral.js` → `FUNCTIONALS.maxfold` |
| `smoothness` | `smoothness — 1−cos φ` | $\dfrac{1}{E}\displaystyle\sum_{e=1}^{E} (1 - \cos\phi_e)$ | `dihedral.js` → `FUNCTIONALS.smoothness` |
| `entropy` | `entropy — H({φ})` | $-\hat{H}(\{\phi_e\})$ (Gaussian KDE, $h = 0.15$) | `dihedral.js` → `FUNCTIONALS.entropy` |

For `entropy` (returning $0$ if $E < 2$), the plug-in Gaussian kernel density estimator and negative differential entropy are:

$$\hat{p}(\phi_i) = \frac{1}{E}\sum_{j=1}^{E} \exp\!\left(-\frac{(\phi_i - \phi_j)^2}{2 h^2}\right) + 10^{-8}, \qquad h = 0.15\text{ rad}$$

$$\hat{H}(\{\phi_e\}) = -\frac{1}{E}\sum_{i=1}^{E} \ln \hat{p}(\phi_i), \qquad g_{\text{entropy}}(\{\phi_e\}) = -\hat{H}(\{\phi_e\})$$

### 4.3 Direction Sign, Repulsion, and Total Loss (`dihedral.js` → `dihedralEnergy()`, `repulsionEnergy()`, `main.js` → `trainStep()`)

The signed dihedral energy is:

$$E_{\text{dih}}(\Theta) = s \cdot \lambda_{\text{dih}} \cdot g(\{\phi_e\}), \qquad s = \begin{cases} +1 & \text{if } \texttt{direction} = \texttt{'min'} \\ -1 & \text{if } \texttt{direction} = \texttt{'max'} \end{cases}$$

To prevent vertex collapse and degenerate zero-area triangles, a softened inverse-square pairwise repulsion term is added whenever $\lambda_{\text{rep}} > 0$:

$$E_{\text{rep}}(\Theta) = \frac{\lambda_{\text{rep}}}{k^2} \sum_{\substack{i, j = 1 \\ i \neq j}}^{k} \frac{1}{\|\mathbf{x}_i - \mathbf{x}_j\|_2^2 + \epsilon_{\text{rep}}}, \qquad \epsilon_{\text{rep}} = 10^{-3}$$

The total objective differentiated at each step is:

$$E_{\text{total}}(\Theta) = E_{\text{dih}}(\Theta) + E_{\text{rep}}(\Theta)$$

Note that `direction = 'max'` negates **only** $E_{\text{dih}}$, never $E_{\text{rep}}$ — repulsion always remains repulsive so points do not collapse into a single location during maximization.

---

## 5. Optimization Loop and Pseudocode

In `main.js` → `trainStep()` and `loop()`, each animation frame performs 3 gradient steps with global $L_2$ norm clipping and Adam (`tf.train.adam(lr)` with TensorFlow.js defaults $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-7}$):

$$\mathbf{g}_t = \nabla_{\Theta} E_{\text{total}}(\Theta_t), \qquad \tilde{\mathbf{g}}_t = \mathbf{g}_t \cdot \min\!\left(1,\ \frac{c}{\|\mathbf{g}_t\|_2}\right)$$

```text
ALGORITHM DihedralAttractorsLoop
INPUT: k, manifold M, functional f, direction dir, lr, λ_dih, λ_rep, retri, clip c
INIT:
  Θ ← tf.variable(M.seed(k))                 # shape [k, M.paramDim]
  opt ← Adam(lr)
  (T, E_int) ← retriangulate(Θ, M)           # Bowyer-Watson Delaunay
  step ← 0

EACH ANIMATION FRAME (while running):
  FOR sub = 1 TO 3:
    IF step > 0 AND (step mod retri == 0):
      (T, E_int) ← retriangulate(Θ, M)
    IF E_int is empty: CONTINUE
    (E_val, g) ← variableGrads(Θ ↦ E_dih(Φ_M(Θ), T, E_int) + E_rep(Φ_M(Θ)))
    norm_g ← ||g||_2
    IF norm_g > c AND norm_g > 0:
      g ← g * (c / norm_g)
    opt.applyGradients(Θ, g)
    lastEnergy ← E_val
    step ← step + 1
  renderFrame(Φ_M(Θ), T, E_int, φ)
```

---

## 6. Complete Symbol and Parameter Table

Every configurable parameter in `main.js` (`CONFIG_SCHEMA`, `DEFAULTS`, slider bindings) and `index.html`:

| Symbol | Code Key / Variable | UI Tab → Section → Label | Default | Valid Range / Options | Meaning |
| --- | --- | --- | --- | --- | --- |
| $k$ | `numPoints` (`state.k`) | Simulation → Domain & Objective → **Points** | `40` | `4`–`200` (int) | Number of vertices sampled on $\mathcal{M}$ |
| $\mathcal{M}$ | `manifold` (`state.manifoldKey`) | Simulation → Domain & Objective → **Manifold** | `'plane'` | `'plane'`, `'sphere'`, `'torus'`, `'saddle'` | Ambient surface constraint $\Phi_{\mathcal{M}}$ |
| $g(\phi)$ | `functional` | Simulation → Domain & Objective → **Functional g(φ)** | `'flatness'` | `'flatness'`, `'uniform'`, `'maxfold'`, `'smoothness'`, `'entropy'` | Scalar reduction over interior dihedral angles |
| $s$ | `direction` | Simulation → Domain & Objective → **Extremize** | `'min'` | `'min'` ($+1$), `'max'` ($-1$) | Sign applied to $E_{\text{dih}}$ before descent |
| $\eta$ | `lr` (`getLR()`, slider `/ 1000`) | Simulation → Optimizer & Weights → **Learn rate** | `0.010` | `0.001`–`0.200` | Adam optimizer learning rate |
| $\lambda_{\text{dih}}$ | `lambdaDih` (`getLambdaDih()`, slider `/ 10`) | Simulation → Optimizer & Weights → **λ dihedral** | `1.0` | `0.0`–`10.0` | Multiplier on the dihedral energy term |
| $\lambda_{\text{rep}}$ | `lambdaRep` (`getLambdaRep()`, slider `/ 100`) | Simulation → Optimizer & Weights → **λ repulsion** | `0.10` | `0.00`–`1.00` | Multiplier on pairwise $1/(d^2 + 10^{-3})$ repulsion |
| $N_{\text{retri}}$ | `retri` (`getRetri()`) | Simulation → Triangulation & Stability → **Re-triangulate** | `10` | `1`–`60` (int) | Optimization steps between Delaunay rebuilds |
| $c$ | `clip` (`getClip()`, slider `/ 10`) | Simulation → Triangulation & Stability → **Grad clip** | `1.0` | `0.1`–`10.0` | Global $L_2$ gradient norm clipping threshold |
| — | `showMesh` | Visuals → Overlays & Camera → **Show mesh triangles** | `true` | boolean | Draw wireframe triangle outlines |
| — | `showPoints` | Visuals → Overlays & Camera → **Show vertices** | `true` | boolean | Draw vertex dots (`r = 3 px`) |
| — | `colorDih` | Visuals → Overlays & Camera → **Color edges by φ** | `true` | boolean | Color interior edges via `hsl(220·φ/π, 70%, 55%)` |
| $(\psi, \theta, z)$ | `camera` (`yaw`, `pitch`, `zoom`) | Canvas drag / wheel / **Reset Camera View** | `(0.6, 0.5, 1.0)` | pitch $\pm(\frac{\pi}{2}-0.01)$, zoom `[0.2, 5.0]` | 3D orthographic camera orbit & zoom |

### Fixed Numerical Constants in Code

| Constant | Value | Location | Role |
| --- | --- | --- | --- |
| $\epsilon_{\text{norm}}$ | `1e-8` | `dihedral.js:45`, `manifolds.js:42` | Zero-division guard for normal & sphere normalization |
| $\epsilon_{\text{clip}}$ | `1e-6` | `dihedral.js:46` | Clamps $\cos\phi \in [-1+10^{-6}, 1-10^{-6}]$ before `acos` |
| $h$ | `0.15` | `dihedral.js:71` | Gaussian KDE bandwidth (radians) for `entropy` |
| $\epsilon_{\text{kde}}$ | `1e-8` | `dihedral.js:76` | Log-density floor in `entropy` |
| $\epsilon_{\text{rep}}$ | `1e-3` | `dihedral.js:100` | Softening length squared in `repulsionEnergy` |
| $(R, r)$ | `(1.0, 0.4)` | `manifolds.js:64-68` | Major and minor radii of `torus` |
| Steps / frame | `3` | `main.js:354` | Optimization substeps per `requestAnimationFrame` |

---

## 7. Complexity, Numerical Stability, and Determinism

- **Per-step complexity:**
  - `faceNormals` & `dihedralAngles`: $O(M + E) = O(k)$ tensor ops.
  - `FUNCTIONALS.entropy`: $O(E^2) = O(k^2)$ due to the dense $[E, E]$ pairwise kernel matrix.
  - `repulsionEnergy`: $O(k^2)$ due to the dense $[k, k]$ pairwise squared-distance matrix.
  - `delaunay2D` (every `retri` steps): $O(k^2)$ worst-case on CPU (scans all existing triangles per inserted point).
  - For $k \le 200$, all dense $O(k^2)$ tensors are at most $\sim 200 \times 200$ (or $\sim 600 \times 600$ for $E \approx 3k$), remaining interactive in the browser.
- **Discontinuous topology switches:** Periodic re-triangulation changes $\mathcal{T}$ and $\mathcal{E}_{\text{int}}$ discretely while Adam retains its momentum buffers $(m_t, v_t)$. This can produce sudden jumps in $E_{\text{total}}$ and brief oscillations when `retri` is very small (`1`–`3`) or `lr` is high.
- **Tensor memory hygiene:** All intermediate tensors are wrapped in `tf.tidy()`, and `state.triTensor`, `state.edgeT1`, `state.edgeT2`, `value`, and `grads` are explicitly disposed. The `#hud` panel displays `tf.memory().numTensors` live so leaks are immediately visible.
- **Determinism:** `manifolds.js` initializes vertices with `Math.random()` (unseeded), so pressing **Reset** produces a fresh random configuration each time.

---

## 8. Discrepancy Audit (Code vs. Informal Prose & Conventions)

In accordance with `EXPERIMENT_DOCS_BEST_PRACTICES.md` (§4.1), the following implementation nuances and prose mismatches are documented explicitly:

1. **Inconsistent triangle winding in `delaunay2D()` (`triangulation.js:74-83`):** Boundary edges of the Bowyer–Watson cavity are keyed with `u < v` and re-emitted as `[u, v, i]` without restoring consistent CCW orientation. As a result, adjacent triangles can have opposite normal signs ($\mathbf{n}_1 \cdot \mathbf{n}_2 < 0$ even on a flat sheet). On `plane`, where $z = 0$ identically, every interior edge has $\phi_e \in \{0, \pi\}$ depending purely on relative winding, and $\nabla_{\Theta} E_{\text{dih}} \equiv \mathbf{0}$ (only `repulsionEnergy` moves points on `plane`).
2. **`smoothness` vs. `maxfold` gradient equivalence (`dihedral.js:62-64`):** `smoothness` computes $\frac{1}{E}\sum(1 - \cos\phi_e) = 1 + g_{\text{maxfold}}(\phi)$. They differ by an additive constant $+1$, so their gradients and trajectories are identical (only the reported scalar energy $E$ shifts by $+1 \cdot \lambda_{\text{dih}}$).
3. **`entropy` sign convention (`dihedral.js:67-80` & `main.js:428-438`):** `FUNCTIONALS.entropy` returns $-\hat{H}(\{\phi\})$, so selecting **Minimize** actually *maximizes* dihedral angle entropy (spreads angles apart), while **Maximize** concentrates angles. The `Saddle Entropy` preset description in `main.js:429` says *"minimizing dihedral angle entropy"* even though its `direction: 'min'` minimizes $-\hat{H}$ (i.e., maximizes entropy).
4. **Sphere projection constant (`main.js:183-186`):** The inline comment reads `use (x,y)/(1.5 - z)`, whereas the executed line uses `denom = 1.6 - z`.
5. **Torus non-periodic triangulation (`main.js:205-210`):** Re-triangulation runs standard 2D Euclidean Delaunay on unwrapped $(u, v)$ parameters rather than periodic $\mathbb{T}^2$ Delaunay, so faces do not stitch across the $u = 0/1$ or $v = 0/1$ seam.
6. **Legacy README features not present in code:** Earlier prose mentioned L-BFGS/QQN optimizers and cube/custom manifolds; the live implementation uses **Adam** exclusively and supports the four manifolds `plane`, `sphere`, `torus`, and `saddle`.
