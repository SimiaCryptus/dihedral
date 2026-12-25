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
    "Regular polyhedra like the icosahedron share a striking property: every crease has the exact same dihedral angle. The uniform-dihedral functional targets this symmetry.",
  setup12:
    "Let's place twelve points on the sphere—the vertex count of an icosahedron—and select uniform-dihedral, which minimizes the variance of all fold angles.",
  run12:
    "Increase the learning rate slightly and press Run. As Adam updates the vertices, the dihedral range narrows and the mesh settles into a balanced polyhedron.",
  orbit12:
    "Pause and orbit around the twelve-vertex shell. Notice how the interior edges converge toward a consistent hue across the facets.",
  scale36:
    "Now raise the point count to thirty-six and run again. The same uniform-fold rule organizes a denser spherical mesh into evenly faceted geodesic patches.",
  outro:
    "Uniform folds turn spherical point clouds into polyhedral attractors. Next, we move beyond the sphere to curved manifolds.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "02-uniform-folds-polyhedra",
    title: "Episode 2 — Uniform Folds & Polyhedral Attractors",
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

test("Episode 2: Uniform-dihedral energy on 12- and 36-vertex spheres", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);
  await installDeterministicRandom(page, 202);

  await showIntroSplash(page, narrator, {
    badge: "Episode 2",
    title: "Uniform Folds & Polyhedra",
    subtitle:
      "Minimize dihedral variance (φ−φ̄)² on the sphere to coax random points toward regular faceted shells.",
    commands: ["12 Vertices", "uniform-dihedral", "36-Vertex Geodesic"],
  });

  await page.goto(appUrl);
  await waitForAppReady(page);

  await narrator.say(page, NARRATION.intro);

  await narrator.speakDuring(page, NARRATION.setup12, async () => {
    await openSettings(page, paced, { dock: "right" });
    await demoSelect(page, page.locator("#manifold"), "sphere", paced, 300);
    await demoSweepSlider(page, "#numPoints", 12, paced, {
      durationMs: 650,
      pauseAfterMs: 200,
    });
    await demoSelect(page, page.locator("#functional"), "uniform", paced, 300);
  });
  await expect(page.locator("#numPointsVal")).toHaveText("12.0");
  await demo.capture(
    page,
    "01-sphere-12-random",
    "Twelve random vertices seeded on the sphere with the uniform-dihedral functional (φ−φ̄)² selected.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.run12, async () => {
    await demoSweepSlider(page, "#lr", 25, paced, {
      durationMs: 450,
      pauseAfterMs: 150,
    });
    await demoSweepSlider(page, "#lambdaRep", 20, paced, {
      durationMs: 450,
      pauseAfterMs: 150,
    });
    await closeSettings(page, paced);
    await demoClick(page, page.locator("#run"), paced, 250);
    await waitForStep(page, 45);
    if (paced) await page.waitForTimeout(1800);
  });
  const stats12 = await readHudStats(page);
  expect(stats12.step).toBeGreaterThanOrEqual(45);
  await demo.capture(
    page,
    "02-sphere-12-converging",
    "Uniform-dihedral optimization running on 12 spherical vertices as fold angles equalize.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.orbit12, async () => {
    await demoClick(page, page.locator("#pause"), paced, 250);
    await demoOrbit3D(page, 0.3, 0.45, 0.72, 0.55, paced, 300);
  });
  await demo.capture(
    page,
    "03-sphere-12-orbited",
    "Paused and orbited 12-vertex polyhedral attractor showing uniform edge coloration.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.scale36, async () => {
    await openSettings(page, paced, { dock: "right" });
    await demoSweepSlider(page, "#numPoints", 36, paced, {
      durationMs: 600,
      pauseAfterMs: 200,
    });
    await closeSettings(page, paced);
    await demoClick(page, page.locator("#run"), paced, 250);
    await waitForStep(page, 36);
    if (paced) await page.waitForTimeout(1600);
    await demoClick(page, page.locator("#pause"), paced, 200);
    await demoOrbit3D(page, 0.65, 0.4, 0.35, 0.6, paced, 250);
  });
  await expect(page.locator("#numPointsVal")).toHaveText("36.0");
  const stats36 = await readHudStats(page);
  expect(stats36.tris).toBeGreaterThan(stats12.tris);
  await demo.capture(
    page,
    "04-sphere-36-geodesic",
    "36 spherical vertices organized by uniform-dihedral energy into a denser faceted shell.",
    { fullPage: false },
  );

  await narrator.say(page, NARRATION.outro);
  await showOutroSplash(page, narrator);
});
