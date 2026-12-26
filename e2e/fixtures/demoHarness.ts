import { createServer, type Server } from "node:http";
import { existsSync, readFileSync, statSync } from "node:fs";
import type { AddressInfo } from "node:net";
import path from "node:path";
import type { Locator, Page } from "@playwright/test";
import {
  DemoNarrator,
  DemoReport,
} from "../../../../packages/e2e-demo-kit/dist/index.js";
import { createSplashHelpers } from "./splash";
import {
  demoClick,
  demoSelect as rawDemoSelect,
  demoType,
  installDemoCursor,
} from "./uiMotion";

export { demoClick, demoType, installDemoCursor };

const PROJECT_NAME = "dihedral";
const REPO_ROOT = path.resolve(import.meta.dirname, "..", "..");
const MATH_ROOT = path.resolve(REPO_ROOT, "..", "..");
export const DEMO_ROOT = path.join(REPO_ROOT, "demo");
export const SERIES_DIR = path.join(DEMO_ROOT, "series");

const LOCAL_TFJS_CANDIDATES = [
  path.join(MATH_ROOT, "experiments", "mesh", "js", "tf.min.js"),
];

const MIME_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".webp": "image/webp",
  ".jpg": "image/jpeg",
  ".wasm": "application/wasm",
  ".txt": "text/plain; charset=utf-8",
};

const splash = createSplashHelpers({
  brandLabel: "Dihedral Attractors",
  repoUrl: "https://math.cognotik.com/experiments/dihedral/index.html",
  installCmd: "cd experiments/dihedral && python3 -m http.server 8080",
});

export const { showIntroSplash, showOutroSplash } = splash;

interface StaticServer {
  url: string;
  stop: () => Promise<void>;
}

async function startStaticAppServer(): Promise<StaticServer> {
  const server: Server = createServer((req, res) => {
    const rawUrl = req.url ?? "/";
    const pathname = decodeURIComponent(rawUrl.split("?")[0] ?? "/");
    const rel = pathname === "/" ? "experiments/dihedral/index.html" : pathname.replace(/^\/+/, "");
    let filePath = path.resolve(MATH_ROOT, rel);

    if (!filePath.startsWith(MATH_ROOT)) {
      res.writeHead(403);
      res.end("Forbidden");
      return;
    }

    if (existsSync(filePath) && statSync(filePath).isDirectory()) {
      filePath = path.join(filePath, "index.html");
    }

    if (!existsSync(filePath) || !statSync(filePath).isFile()) {
      res.writeHead(404);
      res.end(`Not found: ${pathname}`);
      return;
    }

    const ext = path.extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] ?? "application/octet-stream";
    const body = readFileSync(filePath);
    res.writeHead(200, {
      "Content-Type": contentType,
      "Cache-Control": "no-store",
    });
    res.end(body);
  });

  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => resolve());
  });

  const addr = server.address() as AddressInfo;
  const url = `http://127.0.0.1:${addr.port}/experiments/dihedral/index.html`;

  return {
    url,
    stop: () =>
      new Promise<void>((resolve) => {
        server.close(() => resolve());
      }),
  };
}

/**
 * Intercept the CDN TensorFlow.js script and serve a local copy if present so
 * headless runs work reliably offline without network access.
 */
export async function installOfflineTfjsRoute(page: Page): Promise<void> {
  const localPath = LOCAL_TFJS_CANDIDATES.find((p) => existsSync(p));
  if (!localPath) return;
  const body = readFileSync(localPath);
  await page.route("**/tf.min.js", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "text/javascript; charset=utf-8",
      body,
    });
  });
}

/**
 * Install a deterministic Mulberry32 PRNG for Math.random() before navigating
 * so point clouds and triangulations are reproducible across runs.
 * Also wires the offline TensorFlow.js route when a local copy is available.
 */
export async function installDeterministicRandom(
  page: Page,
  seed = 1337,
): Promise<void> {
  await installOfflineTfjsRoute(page);
  await page.addInitScript((s: number) => {
    let a = s >>> 0;
    Math.random = () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }, seed);
}

/**
 * Wait two animation frames so the canvas has painted the latest state.
 */
export async function waitForRender(page: Page): Promise<void> {
  await page.evaluate(
    () =>
      new Promise<void>((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
      ),
  );
}

/**
 * Wait until TensorFlow.js has loaded, points are seeded, and the HUD/telemetry is populated.
 */
export async function waitForAppReady(page: Page, timeoutMs = 30_000): Promise<void> {
  await page.waitForFunction(
    () => {
      const hud = document.getElementById("hud")?.textContent ?? "";
      const telemetry = document.getElementById("telemetry")?.textContent ?? "";
      return (
        hud.includes("step ") &&
        hud.includes("edges ") &&
        hud.includes("tensors ") &&
        telemetry.includes("E ")
      );
    },
    undefined,
    { timeout: timeoutMs },
  );
  await waitForRender(page);
}

/**
 * Trigger a canvas/HUD repaint while paused without moving the camera.
 * In renderer.js, pointerdown on #view invokes onInteract -> schedulePausedRender().
 */
export async function kickCanvasRender(page: Page): Promise<void> {
  await page.evaluate(() => {
    const view = document.getElementById("view");
    if (view) {
      view.dispatchEvent(
        new PointerEvent("pointerdown", {
          bubbles: true,
          pointerId: 1,
          clientX: 0,
          clientY: 0,
        }),
      );
      view.dispatchEvent(
        new PointerEvent("pointerup", {
          bubbles: true,
          pointerId: 1,
          clientX: 0,
          clientY: 0,
        }),
      );
    }
  });
  await waitForRender(page);
}

// ── Shared Experiment UI Shell Helpers ──────────────────────────────────────

/**
 * Open the centralized `.exp-settings-popup` if it is currently closed.
 * Optionally dock it to the right split-pane so the stage remains unobstructed.
 */
export async function openSettings(
  page: Page,
  paced: boolean,
  options: { dock?: "float" | "right"; pauseAfterMs?: number } = {},
): Promise<void> {
  const { dock, pauseAfterMs = 240 } = options;
  const popup = page.locator("#controls");
  if (await popup.isHidden()) {
    await demoClick(page, page.locator("#btn-settings"), paced, pauseAfterMs);
    await popup.waitFor({ state: "visible" });
    await waitForRender(page);
  }
  if (dock) {
    await dockSettings(page, dock === "right", paced, pauseAfterMs);
  }
}

/**
 * Close the centralized `.exp-settings-popup` if it is currently open.
 */
export async function closeSettings(
  page: Page,
  paced: boolean,
  pauseAfterMs = 240,
): Promise<void> {
  const popup = page.locator("#controls");
  if (await popup.isVisible()) {
    await demoClick(page, page.locator("#btn-close-settings"), paced, pauseAfterMs);
    await popup.waitFor({ state: "hidden" });
    await waitForRender(page);
  }
}

/**
 * Dock or undock the `.exp-settings-popup` to the right split-pane.
 */
export async function dockSettings(
  page: Page,
  docked: boolean,
  paced: boolean,
  pauseAfterMs = 220,
): Promise<void> {
  const popup = page.locator("#controls");
  if (await popup.isHidden()) {
    await demoClick(page, page.locator("#btn-settings"), paced, pauseAfterMs);
    await popup.waitFor({ state: "visible" });
  }
  const currentDock = await page.locator("#app").getAttribute("data-dock");
  const isDocked = currentDock === "right" || currentDock === "left";
  if (isDocked !== docked) {
    await demoClick(page, page.locator("#btn-dock"), paced, pauseAfterMs);
    await waitForRender(page);
  }
}

/**
 * Switch to a tab inside `.exp-settings-popup` (`tab-sim`, `tab-vis`, `tab-about`).
 */
export async function selectSettingsTab(
  page: Page,
  tabId: string,
  paced: boolean,
  pauseAfterMs = 220,
): Promise<void> {
  await openSettings(page, paced);
  const tab = page.locator(`#${tabId}`);
  const selected = await tab.getAttribute("aria-selected");
  if (selected !== "true") {
    await demoClick(page, tab, paced, pauseAfterMs);
    await waitForRender(page);
  }
}

/**
 * Expand a collapsible `<details class="exp-section">` by its `data-section-id`.
 */
export async function expandSection(
  page: Page,
  sectionId: string,
  paced: boolean,
  pauseAfterMs = 200,
): Promise<void> {
  await openSettings(page, paced);
  const section = page.locator(`details.exp-section[data-section-id="${sectionId}"]`);
  const isOpen = await section.evaluate((el) => (el as HTMLDetailsElement).open);
  if (!isOpen) {
    await demoClick(page, section.locator("> summary"), paced, pauseAfterMs);
    await waitForRender(page);
  }
}

/**
 * Ensure a control (inside or outside `.exp-settings-popup`) is visible and
 * interactable by opening Settings, switching to its tab, expanding its
 * collapsible `<details class="exp-section">`, and scrolling it into view.
 */
export async function ensureControlVisible(
  page: Page,
  target: string | Locator,
  paced: boolean,
): Promise<Locator> {
  const locator = typeof target === "string" ? page.locator(target) : target;
  const info = await locator.evaluate((el) => {
    const popup = el.closest(".exp-settings-popup");
    const panel = el.closest('[role="tabpanel"]');
    const tabId = panel?.getAttribute("aria-labelledby") ?? null;
    const details = el.closest("details.exp-section") as HTMLDetailsElement | null;
    const sectionId = details?.dataset.sectionId ?? null;
    return {
      inPopup: Boolean(popup),
      tabId,
      sectionId,
    };
  });

  if (info.inPopup) {
    await openSettings(page, paced);
    if (info.tabId) {
      await selectSettingsTab(page, info.tabId, paced);
    }
    if (info.sectionId) {
      await expandSection(page, info.sectionId, paced);
    }
  }

  await locator.scrollIntoViewIfNeeded();
  return locator;
}

/**
 * Ensure a `<select>` control is visible in the settings shell, then select an option.
 */
export async function demoSelect(
  page: Page,
  target: string | Locator,
  value: string,
  paced: boolean,
  postPauseMs = 380,
): Promise<void> {
  const locator = await ensureControlVisible(page, target, paced);
  await rawDemoSelect(page, locator, value, paced, postPauseMs);
  await waitForRender(page);
}

export interface HudStats {
  step: number;
  energy: number;
  edges: number;
  tris: number;
  phiMeanDeg: number | null;
  tensors: number;
}

/**
 * Parse live telemetry from `#hud` (falls back to `#telemetry` for step/energy/phi).
 */
export async function readHudStats(page: Page): Promise<HudStats> {
  const text = (await page.locator("#hud").textContent()) ?? "";
  const telemetry = (await page.locator("#telemetry").textContent()) ?? "";
  const stepMatch = text.match(/step\s+(\d+)/) ?? telemetry.match(/step\s+(\d+)/);
  const energyMatch =
    text.match(/energy\s+([-+0-9.eE]+)/) ?? telemetry.match(/E\s+([-+0-9.eE]+)/);
  const edgesTrisMatch = text.match(/edges\s+(\d+)\s+tris\s+(\d+)/);
  const phiMatch =
    text.match(/φ\s+mean\s+([-+0-9.]+)°/) ?? telemetry.match(/φ\s+([-+0-9.]+)°/);
  const tensorsMatch = text.match(/tensors\s+(\d+)/);

  return {
    step: stepMatch ? Number(stepMatch[1]) : 0,
    energy: energyMatch ? Number(energyMatch[1]) : 0,
    edges: edgesTrisMatch ? Number(edgesTrisMatch[1]) : 0,
    tris: edgesTrisMatch ? Number(edgesTrisMatch[2]) : 0,
    phiMeanDeg: phiMatch ? Number(phiMatch[1]) : null,
    tensors: tensorsMatch ? Number(tensorsMatch[1]) : 0,
  };
}

/**
 * Wait until `#hud` or `#telemetry` reports at least `targetStep`.
 */
export async function waitForStep(
  page: Page,
  targetStep: number,
  timeoutMs = 20_000,
): Promise<void> {
  await page.waitForFunction(
    (minStep: number) => {
      const hud = document.getElementById("hud")?.textContent ?? "";
      const telemetry = document.getElementById("telemetry")?.textContent ?? "";
      const m = hud.match(/step\s+(\d+)/) ?? telemetry.match(/step\s+(\d+)/);
      return m ? Number(m[1]) >= minStep : false;
    },
    targetStep,
    { timeout: timeoutMs },
  );
  await waitForRender(page);
}

/**
 * Smoothly animate a range slider (`<input type="range">`) to `targetValue`,
 * moving the visible cursor along the track when `paced` is true.
 */
export async function demoSweepSlider(
  page: Page,
  selector: string,
  targetValue: number,
  paced: boolean,
  options: { steps?: number; durationMs?: number; pauseAfterMs?: number; kickRender?: boolean } = {},
): Promise<void> {
  const { steps = 16, durationMs = 600, pauseAfterMs = 200, kickRender = false } = options;
  const slider = await ensureControlVisible(page, selector, paced);

  const meta = await slider.evaluate((el) => {
    const input = el as HTMLInputElement;
    return {
      min: parseFloat(input.min || "0"),
      max: parseFloat(input.max || "1"),
      cur: parseFloat(input.value || "0"),
    };
  });

  if (!paced) {
    await slider.evaluate((el, val) => {
      const input = el as HTMLInputElement;
      input.value = String(val);
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
    }, targetValue);
    if (kickRender) await kickCanvasRender(page);
    else await waitForRender(page);
    return;
  }

  const box = await slider.boundingBox();
  const fracFor = (v: number) =>
    meta.max === meta.min ? 0.5 : Math.max(0, Math.min(1, (v - meta.min) / (meta.max - meta.min)));

  if (box) {
    const startX = box.x + 8 + (box.width - 16) * fracFor(meta.cur);
    const y = box.y + box.height / 2;
    await page.evaluate(
      ([cx, cy]) => {
        (window as any).__demoCursorMove?.(cx, cy);
      },
      [startX, y],
    );
    await page.mouse.move(startX, y, { steps: 10 });
    await page.waitForTimeout(70);
  }

  const stepDelay = Math.max(16, Math.round(durationMs / steps));
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const val = Math.round(meta.cur + (targetValue - meta.cur) * t);
    if (box) {
      const x = box.x + 8 + (box.width - 16) * fracFor(val);
      const y = box.y + box.height / 2;
      await page.evaluate(
        ([cx, cy]) => {
          (window as any).__demoCursorMove?.(cx, cy);
        },
        [x, y],
      );
      await page.mouse.move(x, y, { steps: 1 });
    }
    await slider.evaluate((el, v) => {
      const input = el as HTMLInputElement;
      input.value = String(v);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    }, val);
    await page.waitForTimeout(stepDelay);
  }

  await slider.evaluate((el, v) => {
    const input = el as HTMLInputElement;
    input.value = String(v);
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }, targetValue);
  if (kickRender) await kickCanvasRender(page);
  else await waitForRender(page);
  await page.waitForTimeout(pauseAfterMs);
}

/**
 * Toggle a checkbox to a desired boolean state using `demoClick`,
 * automatically opening its tab/section if inside Settings.
 */
export async function demoSetCheckbox(
  page: Page,
  selector: string,
  checked: boolean,
  paced: boolean,
  options: { pauseAfterMs?: number; kickRender?: boolean } = {},
): Promise<void> {
  const { pauseAfterMs = 250, kickRender = false } = options;
  const input = await ensureControlVisible(page, selector, paced);
  const current = await input.isChecked();
  if (current !== checked) {
    await demoClick(page, input, paced, pauseAfterMs);
    if (kickRender) await kickCanvasRender(page);
    else await waitForRender(page);
  }
}

/**
 * Smoothly drag across `#view` to orbit the 3D camera (`yaw`, `pitch`).
 */
export async function demoOrbit3D(
  page: Page,
  fromFx: number,
  fromFy: number,
  toFx: number,
  toFy: number,
  paced: boolean,
  pauseAfterMs = 250,
): Promise<void> {
  const box = await page.locator("#view").boundingBox();
  if (!box) throw new Error("#view canvas not visible");
  const x0 = box.x + box.width * fromFx;
  const y0 = box.y + box.height * fromFy;
  const x1 = box.x + box.width * toFx;
  const y1 = box.y + box.height * toFy;

  if (paced) {
    await page.evaluate(
      ([cx, cy]) => {
        (window as any).__demoCursorMove?.(cx, cy);
      },
      [x0, y0],
    );
  }
  await page.mouse.move(x0, y0, { steps: paced ? 12 : 1 });
  await page.mouse.down();
  const moveSteps = paced ? 26 : 4;
  for (let i = 1; i <= moveSteps; i++) {
    const t = i / moveSteps;
    const x = x0 + (x1 - x0) * t;
    const y = y0 + (y1 - y0) * t;
    if (paced) {
      await page.evaluate(
        ([cx, cy]) => {
          (window as any).__demoCursorMove?.(cx, cy);
        },
        [x, y],
      );
    }
    await page.mouse.move(x, y, { steps: 1 });
  }
  await page.mouse.up();
  await waitForRender(page);
  if (paced) {
    await page.waitForTimeout(pauseAfterMs);
  }
}

/**
 * Smoothly wheel-zoom on `#view` in 3D mode (negative deltaY zooms in).
 */
export async function demoZoom3D(
  page: Page,
  totalDeltaY: number,
  paced: boolean,
  pauseAfterMs = 200,
): Promise<void> {
  const box = await page.locator("#view").boundingBox();
  if (!box) throw new Error("#view canvas not visible");
  const cx = box.x + box.width * 0.5;
  const cy = box.y + box.height * 0.5;
  if (paced) {
    await page.evaluate(
      ([x, y]) => {
        (window as any).__demoCursorMove?.(x, y);
      },
      [cx, cy],
    );
  }
  await page.mouse.move(cx, cy, { steps: paced ? 10 : 1 });

  const steps = paced ? 8 : 1;
  const perStep = totalDeltaY / steps;
  for (let i = 0; i < steps; i++) {
    await page.mouse.wheel(0, perStep);
    if (paced) await page.waitForTimeout(45);
  }
  await waitForRender(page);
  if (paced) {
    await page.waitForTimeout(pauseAfterMs);
  }
}

export interface EpisodeContext {
  slug: string;
  title: string;
  appUrl: string;
  demo: DemoReport;
  narrator: DemoNarrator;
  stopAll: (passed: boolean, rawVideoPath?: string) => Promise<void>;
}

export async function setupEpisode(options: {
  slug: string;
  title: string;
  narrationLines: readonly string[];
}): Promise<EpisodeContext> {
  const episodeDir = path.join(SERIES_DIR, options.slug);
  const demo = new DemoReport({
    demoDir: episodeDir,
    demoRoot: DEMO_ROOT,
    title: options.title,
    projectName: PROJECT_NAME,
    experimentHref: "../../../index.html",
    companionHref: "../../../../../companion/dihedral-attractors/index.html",
  });
  const narrator = new DemoNarrator({
    onSpeak: (text) => demo.logNarration(text),
  });

  demo.init();
  await narrator.prerender(options.narrationLines);

  if (process.env.DEMO_THEME?.trim()) {
    demo.setTheme(process.env.DEMO_THEME.trim());
  }

  const server = await startStaticAppServer();

  return {
    slug: options.slug,
    title: options.title,
    appUrl: server.url,
    demo,
    narrator,
    stopAll: async (passed: boolean, rawVideoPath?: string) => {
      try {
        if (passed && narrator.enabled && rawVideoPath) {
          const composed = narrator.composeVideo(
            rawVideoPath,
            demo.demoDir,
            "video",
          );
          demo.setVideo({
            videoRelPath: path.basename(composed.videoPath),
            srtRelPath: path.basename(composed.srtPath),
            vttRelPath: path.basename(composed.vttPath),
            ttsProvider: composed.provider,
            durationSec: composed.durationSec,
            cueCount: composed.cueCount,
          });
        }
      } finally {
        narrator.cleanup();
        demo.write();
        await server.stop();
      }
    },
  };
}
