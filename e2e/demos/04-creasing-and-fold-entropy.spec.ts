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
    "Not every attractor has to be smooth or uniform. We can also drive meshes toward sharp creases, flip minimization into maximization, or maximize fold diversity.",
  maxfoldMin:
    "On the sphere, select max-fold—minus cosine of phi—with Minimize active. Running the optimizer pulls adjacent faces into sharper folds.",
  flipMax:
    "Now flip Extremize from Minimize to Maximize. Negating the objective immediately reverses the gradient, driving the same mesh toward flatter dihedral angles.",
  entropySetup:
    "Next, switch back to Minimize and choose entropy, H of phi. Using a differentiable Gaussian kernel density estimate, this rewards maximal diversity among fold angles.",
  entropyRun:
    "Reset for a fresh seed and press Run. Instead of collapsing to one hue, the mesh spreads its dihedral angles across the full red-to-blue spectrum.",
  outro:
    "Fold entropy closes the loop with geometric entropy—maximizing structural variety in curvature rather than pairwise distance.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "04-creasing-and-fold-entropy",
    title: "Episode 4 — Creasing, Maximize & Fold Entropy",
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

test("Episode 4: Max-fold creasing, direction flip, and dihedral entropy", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);
  await installDeterministicRandom(page, 404);

  await showIntroSplash(page, narrator, {
    badge: "Episode 4",
    title: "Creasing & Fold Entropy",
    subtitle:
      "Contrast max-fold creasing, Minimize vs. Maximize sign flips, and Gaussian KDE dihedral entropy H({φ}).",
    commands: ["max-fold −cos φ", "Minimize ↔ Maximize", "entropy H({φ})"],
  });

  await page.goto(appUrl);
  await waitForAppReady(page);

  await narrator.say(page, NARRATION.intro);

  await narrator.speakDuring(page, NARRATION.maxfoldMin, async () => {
    await openSettings(page, paced, { dock: "right" });
    await demoSelect(page, page.locator("#manifold"), "sphere", paced, 250);
    await demoSelect(page, page.locator("#functional"), "maxfold", paced, 300);
    await demoSweepSlider(page, "#lr", 20, paced, {
      durationMs: 400,
      pauseAfterMs: 150,
    });
    await closeSettings(page, paced);
    await demoClick(page, page.locator("#run"), paced, 250);
    await waitForStep(page, 33);
    if (paced) await page.waitForTimeout(1500);
  });
  const minStats = await readHudStats(page);
  expect(minStats.step).toBeGreaterThanOrEqual(33);
  await demo.capture(
    page,
    "01-maxfold-minimize",
    "Minimizing max-fold (−cos φ) on the 3D sphere encourages sharper dihedral creases.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.flipMax, async () => {
    await openSettings(page, paced, { dock: "right" });
    await demoSelect(page, page.locator("#direction"), "max", paced, 300);
    await closeSettings(page, paced);
    const curStep = (await readHudStats(page)).step;
    await waitForStep(page, curStep + 33);
    if (paced) await page.waitForTimeout(1500);
  });
  await expect(page.locator("#direction")).toHaveValue("max");
  await demo.capture(
    page,
    "02-maxfold-maximize",
    "Flipping Extremize to Maximize reverses the energy sign, relaxing folds back toward flatter angles.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.entropySetup, async () => {
    await demoClick(page, page.locator("#pause"), paced, 200);
    await openSettings(page, paced, { dock: "right" });
    await demoSelect(page, page.locator("#direction"), "min", paced, 250);
    await demoSelect(page, page.locator("#functional"), "entropy", paced, 300);
    await closeSettings(page, paced);
  });
  await expect(page.locator("#functional")).toHaveValue("entropy");
  await demo.capture(
    page,
    "03-entropy-selected",
    "Selected entropy H({φ}) with Minimize active to maximize Gaussian KDE dihedral diversity.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.entropyRun, async () => {
    await demoClick(page, page.locator("#reset"), paced, 250);
    await page.waitForFunction(
      () => (document.getElementById("hud")?.textContent ?? "").includes("step 0"),
    );
    await demoClick(page, page.locator("#run"), paced, 250);
    await waitForStep(page, 36);
    if (paced) await page.waitForTimeout(1600);
    await demoClick(page, page.locator("#pause"), paced, 200);
    await demoOrbit3D(page, 0.35, 0.5, 0.72, 0.4, paced, 250);
  });
  const entropyStats = await readHudStats(page);
  expect(entropyStats.step).toBeGreaterThanOrEqual(36);
  await demo.capture(
    page,
    "04-entropy-attractor",
    "Dihedral entropy attractor on the sphere displaying a broad spectrum of fold angles.",
    { fullPage: false },
  );

  await narrator.say(page, NARRATION.outro);
  await showOutroSplash(page, narrator);
});
