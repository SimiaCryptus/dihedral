// renderer.js
// Draws points + triangulation onto a responsive HiDPI 2D canvas.
// 3D coords are projected with an interactive rotating orthographic camera.

export class Renderer {
  constructor(canvas, onInteract = null) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onInteract = onInteract;
    this.W = 640;
    this.H = 640;
    this.dpr = 1;
    this.is2D = true;
    // 3D camera state (orbit controls)
    this.yaw = 0.6; // rotation around Y (azimuth)
    this.pitch = 0.5; // tilt around X (elevation)
    this.zoom = 1.0; // zoom factor
    this._drag = null; // truthy while pointer orbiting
    this._pointers = new Map();
    this._pinchDist = null;
    // Theme-aware colors
    this.pointColor = '#4fd1c5';
    this.meshColor = 'rgba(120, 150, 180, 0.25)';
    this.syncColors();
    this.resize();
    this._bindControls();
  }

  syncColors() {
    if (typeof getComputedStyle === 'undefined') return;
    const cs = getComputedStyle(document.documentElement);
    const brand = cs.getPropertyValue('--color-brand').trim();
    const border = cs.getPropertyValue('--color-border').trim();
    if (brand) this.pointColor = brand;
    if (border) {
      this.meshColor = `color-mix(in oklab, ${border} 42%, transparent)`;
    }
  }

  resize() {
    const r = this.canvas.getBoundingClientRect();
    const w = Math.max(1, r.width || this.canvas.clientWidth || 640);
    const h = Math.max(1, r.height || this.canvas.clientHeight || 640);
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    this.W = w;
    this.H = h;
    this.dpr = dpr;
    const pxW = Math.max(1, Math.round(w * dpr));
    const pxH = Math.max(1, Math.round(h * dpr));
    if (this.canvas.width !== pxW || this.canvas.height !== pxH) {
      this.canvas.width = pxW;
      this.canvas.height = pxH;
    }
  }

  resetCamera() {
    this.yaw = 0.6;
    this.pitch = 0.5;
    this.zoom = 1.0;
  }

  _pointerDistance() {
    const pts = [...this._pointers.values()];
    if (pts.length < 2) return null;
    return Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
  }

  _notifyInteract() {
    if (typeof this.onInteract === 'function') this.onInteract();
  }

  _bindControls() {
    const c = this.canvas;
    const lim = Math.PI / 2 - 0.01;

    c.addEventListener('pointerdown', (e) => {
      this._pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      this._drag = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch };
      c.classList.add('is-orbiting');
      try {
        c.setPointerCapture(e.pointerId);
      } catch {
        /* ignore */
      }
      if (this._pointers.size === 2) {
        this._pinchDist = this._pointerDistance();
      }
      this._notifyInteract();
    });

    c.addEventListener('pointermove', (e) => {
      const prev = this._pointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      this._pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (this.is2D) return;

      if (this._pointers.size === 1) {
        this.yaw += dx * 0.01;
        this.pitch = Math.max(-lim, Math.min(lim, this.pitch + dy * 0.01));
        this._notifyInteract();
      } else if (this._pointers.size === 2) {
        const dist = this._pointerDistance();
        if (this._pinchDist && dist) {
          this.zoom = Math.max(0.2, Math.min(5, this.zoom * (dist / this._pinchDist)));
          this._notifyInteract();
        }
        this._pinchDist = dist;
      }
    });

    const releasePointer = (e) => {
      this._pointers.delete(e.pointerId);
      if (this._pointers.size < 2) this._pinchDist = null;
      if (this._pointers.size === 0) {
        this._drag = null;
        c.classList.remove('is-orbiting');
      }
    };
    c.addEventListener('pointerup', releasePointer);
    c.addEventListener('pointercancel', releasePointer);

    c.addEventListener(
      'wheel',
      (e) => {
        if (this.is2D) return;
        e.preventDefault();
        const factor = Math.exp(-e.deltaY * 0.001);
        this.zoom = Math.max(0.2, Math.min(5, this.zoom * factor));
        this._notifyInteract();
      },
      { passive: false }
    );
  }

  project(coords3, is2D) {
    // coords3: Float32Array flat [k*3]; returns array of [sx,sy,depth]
    const k = coords3.length / 3;
    const out = new Array(k);
    // yaw (azimuth) around Y, pitch (elevation) tilt around X
    const s = this.is2D ? 0 : Math.sin(this.yaw);
    const c = this.is2D ? 1 : Math.cos(this.yaw);
    const tilt = this.is2D ? 0 : this.pitch;
    const ct = Math.cos(tilt),
      st = Math.sin(tilt);
    let minx = Infinity,
      maxx = -Infinity,
      miny = Infinity,
      maxy = -Infinity;
    const proj = new Array(k);
    for (let i = 0; i < k; i++) {
      let x = coords3[i * 3],
        y = coords3[i * 3 + 1],
        z = coords3[i * 3 + 2];
      // rotate around Y then tilt around X
      let rx = c * x + s * z;
      let rz = -s * x + c * z;
      let ry = ct * y - st * rz;
      let depth = st * y + ct * rz;
      proj[i] = [rx, ry, depth];
      if (rx < minx) minx = rx;
      if (rx > maxx) maxx = rx;
      if (ry < miny) miny = ry;
      if (ry > maxy) maxy = ry;
    }
    const spanX = maxx - minx || 1,
      spanY = maxy - miny || 1;
    const span = Math.max(spanX, spanY);
    const pad = Math.max(48, Math.min(this.W, this.H) * 0.09);
    const zoom = this.is2D ? 1 : this.zoom;
    const scale = ((Math.min(this.W, this.H) - 2 * pad) / span) * zoom;
    const cx = (minx + maxx) / 2,
      cy = (miny + maxy) / 2;
    for (let i = 0; i < k; i++) {
      const [rx, ry, depth] = proj[i];
      out[i] = [this.W / 2 + (rx - cx) * scale, this.H / 2 - (ry - cy) * scale, depth];
    }
    return out;
  }

  dihColor(phi) {
    // phi in [0,pi]; map to hue (flat=blue, folded=red)
    const t = phi / Math.PI; // 0..1
    const hue = 220 - 220 * (1 - t); // 0 -> red, 1 -> blue
    return `hsl(${hue}, 70%, 55%)`;
  }

  draw(coords3, tri, edges, phiArr, opts) {
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.W, this.H);
    this.is2D = opts.is2D;

    const P = this.project(coords3, opts.is2D);

    // mesh triangles
    if (opts.showMesh) {
      ctx.lineWidth = 1;
      ctx.strokeStyle = this.meshColor;
      for (const [a, b, c] of tri) {
        if (!P[a] || !P[b] || !P[c]) continue;
        ctx.beginPath();
        ctx.moveTo(P[a][0], P[a][1]);
        ctx.lineTo(P[b][0], P[b][1]);
        ctx.lineTo(P[c][0], P[c][1]);
        ctx.closePath();
        ctx.stroke();
      }
    }

    // interior edges colored by dihedral angle
    if (opts.colorDih && phiArr) {
      ctx.lineWidth = 2;
      edges.forEach((e, i) => {
        if (!P[e.a] || !P[e.b]) return;
        ctx.strokeStyle = this.dihColor(phiArr[i]);
        ctx.beginPath();
        ctx.moveTo(P[e.a][0], P[e.a][1]);
        ctx.lineTo(P[e.b][0], P[e.b][1]);
        ctx.stroke();
      });
    }

    // points
    if (opts.showPoints) {
      ctx.fillStyle = this.pointColor;
      for (let i = 0; i < P.length; i++) {
        const [x, y] = P[i];
        ctx.beginPath();
        ctx.arc(x, y, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}
