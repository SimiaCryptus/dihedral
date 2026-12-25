import { expect, test } from "@playwright/test";
import {
  closeSettings,
  demoClick,
  demoOrbit3D,
  demoSelect,
  demoSetCheckbox,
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
    "Welcome to Dihedral Attractors, rung four of the geometric energy ladder. Instead of distances, we optimize the fold angles between adjacent mesh triangles.",
  sphere:
    "On the flat plane every crease is trivial. Let's switch to a three-dimensional sphere so interior edges carry genuine dihedral angles.",
  runFlatness:
    "Press Run with the flatness functional selected. Adam gradient descent lowers the squared deviation from one hundred eighty degrees, smoothing sharp creases in real time.",
  orbit:
    "Pause the flow and drag the canvas to orbit in three dimensions. Red edges mark sharp folds while blue edges indicate flatter transitions.",
  layers:
    "Toggle the mesh wireframe, vertices, and dihedral color overlay to inspect how the fold-angle spectrum maps onto the underlying triangulation.",
  outro:
    "Next, we will switch from flatness to uniform folds to see polyhedral symmetry emerge on the sphere.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "01-overview-and-flatness",
    title: "Episode 1 — Overview & Dihedral Flatness",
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

test("Episode 1: Overview, 3D sphere, and flatness descent", async ({ page }) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);
  await installDeterministicRandom(page, 101);

  await showIntroSplash(page, narrator, {
    badge: "Episode 1",
    title: "Overview & Dihedral Flatness",
    subtitle:
      "Explore the triangulation HUD, switch to the 3D sphere, and minimize fold curvature with flatness energy.",
    commands: ["Plane -> Sphere", "Flatness (φ−π)²", "3D Orbit & Layers"],
  });

  await page.goto(appUrl);
  await expect(page.locator("#view")).toBeVisible();
  await waitForAppReady(page);

  await narrator.say(page, NARRATION.intro);
  await demo.capture(
    page,
    "01-initial-plane",
    "Initial Dihedral Attractors workspace on the 2D Plane with 40 points and live HUD telemetry.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.sphere, async () => {
    await openSettings(page, paced, { dock: "right" });
    await demoSelect(page, page.locator("#manifold"), "sphere", paced, 350);
    await closeSettings(page, paced);
  });
  const initialStats = await readHudStats(page);
  expect(initialStats.edges).toBeGreaterThan(0);
  expect(initialStats.tris).toBeGreaterThan(0);
  await demo.capture(
    page,
    "02-sphere-seeded",
    "Switched to Sphere (3D): interior edges are colored by dihedral angle φ from red (sharp) to blue (flat).",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.runFlatness, async () => {
    await demoClick(page, page.locator("#run"), paced, 300);
    await waitForStep(page, 36);
    if (paced) await page.waitForTimeout(1800);
  });
  const afterRunStats = await readHudStats(page);
  expect(afterRunStats.step).toBeGreaterThanOrEqual(36);
  await demo.capture(
    page,
    "03-flatness-flowing",
    "Minimizing flatness (φ−π)² via Adam gradient descent with periodic Delaunay re-triangulation.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.orbit, async () => {
    await demoClick(page, page.locator("#pause"), paced, 250);
    await demoOrbit3D(page, 0.35, 0.5, 0.72, 0.38, paced, 300);
    await demoOrbit3D(page, 0.72, 0.38, 0.45, 0.65, paced, 250);
  });
  await demo.capture(
    page,
    "04-sphere-orbited",
    "Paused and orbited the 3D sphere to inspect the dihedral angle colormap across the mesh.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.layers, async () => {
    await openSettings(page, paced, { dock: "right" });
    await demoSetCheckbox(page, "#showMesh", false, paced, { pauseAfterMs: 350 });
    await demoSetCheckbox(page, "#colorDih", false, paced, { pauseAfterMs: 350 });
    await demoSetCheckbox(page, "#showMesh", true, paced, { pauseAfterMs: 350 });
    await demoSetCheckbox(page, "#colorDih", true, paced, { pauseAfterMs: 300 });
    await closeSettings(page, paced);
  });
  await expect(page.locator("#showMesh")).toBeChecked();
  await expect(page.locator("#colorDih")).toBeChecked();
  await demo.capture(
    page,
    "05-layers-restored",
    "All three display layers active: triangle wireframe, cyan vertices, and dihedral φ edge coloring.",
    { fullPage: false },
  );

  await narrator.say(page, NARRATION.outro);
  await showOutroSplash(page, narrator);
});
