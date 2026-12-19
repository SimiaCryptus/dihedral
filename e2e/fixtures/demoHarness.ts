import { createServer, type Server } from "node:http";
import { existsSync, readFileSync, statSync } from "node:fs";
import type { AddressInfo } from "node:net";
import path from "node:path";
import type { Page } from "@playwright/test";
import { DemoReport } from "../demoReport";
import { DemoNarrator } from "../narrator";
import { createSplashHelpers } from "./splash";
import {
  demoClick,
  demoSelect,
  demoType,
  installDemoCursor,
} from "./uiMotion";

export { demoClick, demoSelect, demoType, installDemoCursor };

const PROJECT_NAME = "dihedral";
const REPO_ROOT = path.resolve(import.meta.dirname, "..", "..");
export const DEMO_ROOT = path.join(REPO_ROOT, "demo");
export const SERIES_DIR = path.join(DEMO_ROOT, "series");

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
    const rel = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
    let filePath = path.resolve(REPO_ROOT, rel);

    if (!filePath.startsWith(REPO_ROOT)) {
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
  const url = `http://127.0.0.1:${addr.port}/`;

  return {
    url,
    stop: () =>
      new Promise<void>((resolve) => {
        server.close(() => resolve());
      }),
  };
}

/**
 * Install a deterministic Mulberry32 PRNG for Math.random() before navigating
 * so point clouds and triangulations are reproducible across runs.
 */
export async function installDeterministicRandom(
  page: Page,
  seed = 1337,
): Promise<void> {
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
 * Wait until TensorFlow.js has loaded, points are seeded, and the HUD is populated.
 */
export async function waitForAppReady(page: Page, timeoutMs = 30_000): Promise<void> {
  await page.waitForFunction(
    () => {
      const hud = document.getElementById("hud")?.textContent ?? "";
      return hud.includes("step ") && hud.includes("edges ") && hud.includes("tensors ");
    },
    undefined,
    { timeout: timeoutMs },
  );
  await waitForRender(page);
}

/**
 * Trigger a canvas/HUD repaint while paused without moving the camera.
 * In main.js, mousedown on #view invokes renderFrame() when paused.
 */
export async function kickCanvasRender(page: Page): Promise<void> {
  await page.evaluate(() => {
    const view = document.getElementById("view");
    if (view) {
      view.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, clientX: 0, clientY: 0 }));
      window.dispatchEvent(new MouseEvent("mouseup", { bubbles: true }));
    }
  });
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
 * Parse live telemetry from `#hud`.
 */
export async function readHudStats(page: Page): Promise<HudStats> {
  const text = (await page.locator("#hud").textContent()) ?? "";
  const stepMatch = text.match(/step\s+(\d+)/);
  const energyMatch = text.match(/energy\s+([-+0-9.eE]+)/);
  const edgesTrisMatch = text.match(/edges\s+(\d+)\s+tris\s+(\d+)/);
  const phiMatch = text.match(/φ\s+mean\s+([-+0-9.]+)°/);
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
 * Wait until `#hud` reports at least `targetStep`.
 */
export async function waitForStep(
  page: Page,
  targetStep: number,
  timeoutMs = 20_000,
): Promise<void> {
  await page.waitForFunction(
    (minStep: number) => {
      const hud = document.getElementById("hud")?.textContent ?? "";
      const m = hud.match(/step\s+(\d+)/);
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
  const slider = page.locator(selector);
  await slider.scrollIntoViewIfNeeded();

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
 * optionally kicking a canvas render if paused.
 */
export async function demoSetCheckbox(
  page: Page,
  selector: string,
  checked: boolean,
  paced: boolean,
  options: { pauseAfterMs?: number; kickRender?: boolean } = {},
): Promise<void> {
  const { pauseAfterMs = 250, kickRender = true } = options;
  const input = page.locator(selector);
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

  await page.mouse.move(x0, y0, { steps: paced ? 12 : 1 });
  await page.mouse.down();
  await page.mouse.move(x1, y1, { steps: paced ? 26 : 4 });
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
  });
  const narrator = new DemoNarrator();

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
