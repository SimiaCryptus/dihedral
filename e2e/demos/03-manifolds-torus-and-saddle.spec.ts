import { expect, test } from "@playwright/test";
import {
  closeSettings,
  demoClick,
  demoOrbit3D,
  demoSelect,
  demoSweepSlider,
  demoZoom3D,
  installDemoCursor,
  installDeterministicRandom,
  openSettings,
  readHudStats,
  setupEpisode,
  showIntroSplash,
  showOutroSplash,
  waitForAppReady,
  waitForStep,
  type EpisodeContext,
} from "../fixtures/demoHarness";

const NARRATION = {
  intro:
    "Dihedral angles encode surface curvature directly. Let's see how the same energy landscape behaves when points are constrained to a torus and a hyperbolic saddle.",
  torusSetup:
    "Switch the manifold to Torus with forty-eight points, and choose smoothness—one minus cosine of phi—to minimize bending across the ring.",
  torusRun:
    "Press Run and watch the parametric points glide across the torus while Delaunay connectivity re-knits in parameter space.",
  torusInspect:
    "Pause, orbit, and zoom in to examine the torus. Inner edges carry negative Gaussian curvature while the outer rim curves positively.",
  saddleSetup:
    "Now switch to the Saddle manifold, z equals x squared minus y squared, with flatness energy to see how the solver adapts to pure negative curvature.",
  saddleRun:
    "Run the descent and orbit the hyperbolic paraboloid. Points spread along the curved sheet while the dihedral colormap tracks every ridge and valley.",
  outro:
    "Each manifold imprints its own topology onto the dihedral attractor. Next, we push in the opposite direction with creasing and fold entropy.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "03-manifolds-torus-and-saddle",
    title: "Episode 3 — Curved Manifolds: Torus & Saddle",
    narrationLines: Object.values(NARRATION),
  });
});

test.beforeEach(({}, testInfo) => {
  ep?.demo.startSection(testInfo.title);
});

test.afterEach(async ({ page }, testInfo) => {
  const video = page.video();
  if (video) {
    rawVideoPath = await video.path();
  }
  passed = testInfo.status === "passed";
  ep?.demo.endSection(passed ? "passed" : "failed", testInfo.duration);
});

test.afterAll(async () => {
  await ep?.stopAll(passed, rawVideoPath);
});

test("Episode 3: Smoothness on Torus and flatness on Saddle", async ({ page }) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);
  await installDeterministicRandom(page, 303);

  await showIntroSplash(page, narrator, {
    badge: "Episode 3",
    title: "Curved Manifolds: Torus & Saddle",
    subtitle:
      "Constrain vertices to a 3D torus and hyperbolic saddle (z = x² − y²) and inspect curvature-driven flows.",
    commands: ["Torus (3D)", "Smoothness 1−cos φ", "Saddle z=x²−y²"],
  });

  await page.goto(appUrl);
  await waitForAppReady(page);

  await narrator.say(page, NARRATION.intro);

  await narrator.speakDuring(page, NARRATION.torusSetup, async () => {
    await openSettings(page, paced, { dock: "right" });
    await demoSelect(page, page.locator("#manifold"), "torus", paced, 300);
    await demoSweepSlider(page, "#numPoints", 48, paced, {
      durationMs: 500,
      pauseAfterMs: 150,
    });
    await demoSelect(page, page.locator("#functional"), "smoothness", paced, 300);
    await closeSettings(page, paced);
  });
  await expect(page.locator("#manifold")).toHaveValue("torus");
  await demo.capture(
    page,
    "01-torus-initial",
    "Torus (3D) seeded with 48 vertices and smoothness functional (1 − cos φ) selected.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.torusRun, async () => {
    await demoClick(page, page.locator("#run"), paced, 250);
    await waitForStep(page, 36);
    if (paced) await page.waitForTimeout(1600);
  });
  const torusStats = await readHudStats(page);
  expect(torusStats.step).toBeGreaterThanOrEqual(36);
  await demo.capture(
    page,
    "02-torus-smoothness",
    "Smoothness minimization running on the 3D torus with periodic parameter-space re-triangulation.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.torusInspect, async () => {
    await demoClick(page, page.locator("#pause"), paced, 200);
    await demoOrbit3D(page, 0.35, 0.45, 0.72, 0.32, paced, 250);
    await demoZoom3D(page, -320, paced, 250);
  });
  await demo.capture(
    page,
    "03-torus-orbited-zoomed",
    "Orbited and zoomed view of the 3D torus showing dihedral fold colors across inner and outer curvature.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.saddleSetup, async () => {
    await demoZoom3D(page, 320, paced, 150);
    await openSettings(page, paced, { dock: "right" });
    await demoSelect(page, page.locator("#manifold"), "saddle", paced, 300);
    await demoSelect(page, page.locator("#functional"), "flatness", paced, 300);
    await closeSettings(page, paced);
  });
  await expect(page.locator("#manifold")).toHaveValue("saddle");
  await demo.capture(
    page,
    "04-saddle-initial",
    "Saddle manifold (z = x² − y²) initialized with 48 vertices and flatness functional.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.saddleRun, async () => {
    await demoClick(page, page.locator("#run"), paced, 250);
    await waitForStep(page, 36);
    if (paced) await page.waitForTimeout(1400);
    await demoClick(page, page.locator("#pause"), paced, 200);
    await demoOrbit3D(page, 0.3, 0.55, 0.7, 0.35, paced, 250);
  });
  const saddleStats = await readHudStats(page);
  expect(saddleStats.step).toBeGreaterThanOrEqual(36);
  await demo.capture(
    page,
    "05-saddle-orbited",
    "Hyperbolic saddle after flatness optimization, orbited to reveal the curved mesh.",
    { fullPage: false },
  );

  await narrator.say(page, NARRATION.outro);
  await showOutroSplash(page, narrator);
});
