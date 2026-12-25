import { expect, test } from "@playwright/test";
import {
  closeSettings,
  demoClick,
  demoOrbit3D,
  demoSelect,
  demoSweepSlider,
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
    "Because the triangulation re-knits as points migrate, solver stability matters. Let's explore the regularization and optimizer controls that shape convergence.",
  repulsionLow:
    "On a forty-five-point sphere with uniform-dihedral, set repulsion to zero and run. Without pairwise spacing, points can drift close together in pursuit of local fold targets.",
  repulsionHigh:
    "Now raise lambda repulsion to zero point five and adjust lambda dihedral. The softened inverse-square repulsion spreads vertices evenly across the sphere while fold forces refine the facets.",
  retriAndClip:
    "Tune the learning rate, re-triangulation interval, and gradient clip norm live. Lowering the clip norm tames steep spikes when triangles flip during re-meshing.",
  resetCompare:
    "Finally, click Reset to clear the step counter and re-seed a fresh random point cloud, ready for your own experiments.",
  outro:
    "That completes our tour of Dihedral Attractors. Try combining manifolds, functionals, and solver weights to discover new folded resting shapes.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "05-solver-dynamics-and-regularization",
    title: "Episode 5 — Solver Tuning, Repulsion & Re-triangulation",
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

test("Episode 5: Repulsion balance, re-triangulation cadence, and gradient clipping", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);
  await installDeterministicRandom(page, 505);

  await showIntroSplash(page, narrator, {
    badge: "Episode 5",
    title: "Solver Dynamics & Regularization",
    subtitle:
      "Balance λ dihedral vs. λ repulsion, tune learning rate, re-triangulation cadence, and gradient norm clipping.",
    commands: ["λ repulsion", "Re-triangulate N", "Grad Clip Norm"],
  });

  await page.goto(appUrl);
  await waitForAppReady(page);

  await narrator.say(page, NARRATION.intro);

  await narrator.speakDuring(page, NARRATION.repulsionLow, async () => {
    await openSettings(page, paced, { dock: "right" });
    await demoSelect(page, page.locator("#manifold"), "sphere", paced, 250);
    await demoSweepSlider(page, "#numPoints", 45, paced, {
      durationMs: 400,
      pauseAfterMs: 120,
    });
    await demoSelect(page, page.locator("#functional"), "uniform", paced, 250);
    await demoSweepSlider(page, "#lambdaRep", 0, paced, {
      durationMs: 400,
      pauseAfterMs: 150,
    });
    await demoClick(page, page.locator("#run"), paced, 250);
    await waitForStep(page, 30);
    if (paced) await page.waitForTimeout(1200);
  });
  await expect(page.locator("#lambdaRepVal")).toHaveText("0.000");
  await demo.capture(
    page,
    "01-zero-repulsion",
    "Running uniform-dihedral with λ repulsion = 0.000 allows points to cluster locally.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.repulsionHigh, async () => {
    await demoSweepSlider(page, "#lambdaRep", 50, paced, {
      durationMs: 550,
      pauseAfterMs: 150,
    });
    await demoSweepSlider(page, "#lambdaDih", 18, paced, {
      durationMs: 450,
      pauseAfterMs: 150,
    });
    const curStep = (await readHudStats(page)).step;
    await waitForStep(page, curStep + 33);
    if (paced) await page.waitForTimeout(1400);
  });
  await expect(page.locator("#lambdaRepVal")).toHaveText("0.500");
  await expect(page.locator("#lambdaDihVal")).toHaveText("1.8");
  await demo.capture(
    page,
    "02-balanced-repulsion",
    "Raising λ repulsion to 0.500 and λ dihedral to 1.8 spreads vertices evenly while optimizing folds.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.retriAndClip, async () => {
    await demoSweepSlider(page, "#lr", 22, paced, {
      durationMs: 400,
      pauseAfterMs: 120,
    });
    await demoSweepSlider(page, "#retri", 5, paced, {
      durationMs: 400,
      pauseAfterMs: 120,
    });
    await demoSweepSlider(page, "#clip", 5, paced, {
      durationMs: 400,
      pauseAfterMs: 120,
    });
    const curStep = (await readHudStats(page)).step;
    await waitForStep(page, curStep + 30);
    if (paced) await page.waitForTimeout(1200);
    await demoClick(page, page.locator("#pause"), paced, 200);
    await closeSettings(page, paced);
    await demoOrbit3D(page, 0.35, 0.45, 0.7, 0.55, paced, 250);
  });
  await expect(page.locator("#retriVal")).toHaveText("5.0");
  await expect(page.locator("#clipVal")).toHaveText("0.500");
  await demo.capture(
    page,
    "03-tuned-solver-orbited",
    "Tuned solver (lr 0.022, re-triangulate every 5 steps, grad clip 0.5) paused and orbited.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.resetCompare, async () => {
    await demoClick(page, page.locator("#reset"), paced, 300);
    await page.waitForFunction(
      () => (document.getElementById("hud")?.textContent ?? "").includes("step 0"),
    );
  });
  const resetStats = await readHudStats(page);
  expect(resetStats.step).toBe(0);
  await demo.capture(
    page,
    "04-fresh-reset",
    "Reset clears the step counter to 0 and seeds a fresh random spherical point cloud.",
    { fullPage: false },
  );

  await narrator.say(page, NARRATION.outro);
  await showOutroSplash(page, narrator);
});
