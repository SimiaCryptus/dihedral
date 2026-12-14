import { execFileSync } from 'node:child_process';
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import path from 'node:path';

const PROJECT_DIR = import.meta.dirname;
const DEMO_DIR = path.resolve(PROJECT_DIR, '..');
const SERIES_DIR = path.join(DEMO_DIR, 'series');
const ASSETS_CLIPS_DIR = path.join(PROJECT_DIR, 'assets', 'clips');

const config = JSON.parse(readFileSync(path.join(PROJECT_DIR, 'trailer.config.json'), 'utf8'));

const W = config.width ?? 1920;
const H = config.height ?? 1080;
const defaults = {
  trimMode: 'gameplay',
  maxDurationSec: 15,
  playbackRate: 1.0,
  hasAudio: true,
  showChapterBanner: true,
  chapterBannerDurationSec: 3.0,
  showCallouts: true,
  maxCalloutsPerClip: 2,
  ...config.defaults,
};

function round3(n) {
  return Math.round(n * 1000) / 1000;
}

function escapeHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function decodeHtmlEntities(s) {
  return String(s ?? '')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&mdash;/g, '—')
    .replace(/&ndash;/g, '–');
}

function escapeAttrJson(obj) {
  return escapeHtml(JSON.stringify(obj));
}

function readJsonIfExists(filePath) {
  if (!existsSync(filePath)) return null;
  try {
    return JSON.parse(readFileSync(filePath, 'utf8'));
  } catch {
    return null;
  }
}

function probeVideoDurationSec(videoPath) {
  try {
    const out = execFileSync(
      'ffprobe',
      [
        '-v',
        'error',
        '-show_entries',
        'format=duration',
        '-of',
        'default=noprint_wrappers=1:nokey=1',
        videoPath,
      ],
      { encoding: 'utf8' }
    ).trim();
    const parsed = Number.parseFloat(out);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  } catch {
    // Fallback below if ffprobe is unavailable
  }
  return 15;
}

function readEpisodeTitleFromHtml(epDir, fallbackSlug) {
  const htmlPath = path.join(epDir, 'index.html');
  if (!existsSync(htmlPath)) return fallbackSlug;
  try {
    const html = readFileSync(htmlPath, 'utf8');
    const titleMatch =
      html.match(/<h1[^>]*>([\s\S]*?)<\/h1>/i) || html.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    if (titleMatch) {
      return decodeHtmlEntities(titleMatch[1].replace(/<[^>]+>/g, '').trim());
    }
  } catch {
    // ignore
  }
  return fallbackSlug;
}

function parseVttTimestamp(ts) {
  const parts = ts.trim().split(':');
  if (parts.length === 3) {
    return Number(parts[0]) * 3600 + Number(parts[1]) * 60 + Number(parts[2]);
  }
  if (parts.length === 2) {
    return Number(parts[0]) * 60 + Number(parts[1]);
  }
  return Number(ts) || 0;
}

function parseVttCues(vttPath) {
  if (!existsSync(vttPath)) return [];
  const raw = readFileSync(vttPath, 'utf8').replace(/\r\n/g, '\n');
  const cues = [];
  const re =
    /((?:\d{2}:)?\d{2}:\d{2}\.\d{3})\s*-->\s*((?:\d{2}:)?\d{2}:\d{2}\.\d{3})[^\n]*\n([\s\S]*?)(?=\n\n|$)/g;
  let match;
  while ((match = re.exec(raw)) !== null) {
    const start = parseVttTimestamp(match[1]);
    const end = parseVttTimestamp(match[2]);
    const text = match[3].replace(/\n+/g, ' ').trim();
    if (Number.isFinite(start) && Number.isFinite(end) && end > start) {
      cues.push({ start, end, text });
    }
  }
  return cues;
}

function discoverSeriesEpisodes() {
  const seriesManifest = readJsonIfExists(path.join(SERIES_DIR, 'series.json'));
  if (seriesManifest && Array.isArray(seriesManifest.episodes)) {
    return seriesManifest.episodes
      .filter((ep) => ep.hasVideo !== false)
      .map((ep) => ({ slug: ep.slug, label: ep.title }));
  }

  if (!existsSync(SERIES_DIR)) return [];
  return readdirSync(SERIES_DIR, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name)
    .sort()
    .filter((slug) => existsSync(path.join(SERIES_DIR, slug, 'video.mp4')))
    .map((slug) => ({
      slug,
      label: readEpisodeTitleFromHtml(path.join(SERIES_DIR, slug), slug),
    }));
}

/**
 * Maps a normalized [0..1] point from a source video's viewport into the
 * destination 1920x1080 canvas when the video is displayed with
 * `object-fit: contain`.
 */
function mapContainPoint(srcViewport, normX, normY) {
  const srcW = srcViewport?.width || 1440;
  const srcH = srcViewport?.height || 1000;
  const scale = Math.min(W / srcW, H / srcH);
  const drawW = srcW * scale;
  const drawH = srcH * scale;
  const offsetX = (W - drawW) / 2;
  const offsetY = (H - drawH) / 2;
  return {
    x: Math.round(offsetX + normX * drawW),
    y: Math.round(offsetY + normY * drawH),
  };
}

function syncClipAsset(slug, sourceVideoPath) {
  mkdirSync(ASSETS_CLIPS_DIR, { recursive: true });
  const destPath = path.join(ASSETS_CLIPS_DIR, `${slug}.mp4`);
  const needsCopy =
    !existsSync(destPath) ||
    statSync(sourceVideoPath).mtimeMs > statSync(destPath).mtimeMs ||
    statSync(sourceVideoPath).size !== statSync(destPath).size;
  if (needsCopy) {
    copyFileSync(sourceVideoPath, destPath);
  }
  return `assets/clips/${slug}.mp4`;
}

/**
 * Instantiates a reusable scene template into `compositions/generated/<id>.html`
 * with matching `data-composition-id` and `window.__timelines["<id>"]` so every
 * HyperFrames host, scene root, and timeline key match exactly.
 */
function writeInstancedScene(templateFile, instanceId, templateId, replacements = {}) {
  const genDir = path.join(PROJECT_DIR, 'compositions', 'generated');
  mkdirSync(genDir, { recursive: true });
  const raw = readFileSync(path.join(PROJECT_DIR, 'compositions', templateFile), 'utf8');
  let instanced = raw
    .replaceAll(`data-composition-id="${templateId}"`, `data-composition-id="${instanceId}"`)
    .replaceAll(`window.__timelines["${templateId}"]`, `window.__timelines["${instanceId}"]`)
    .replaceAll(`window.__timelines['${templateId}']`, `window.__timelines["${instanceId}"]`);
  for (const [token, value] of Object.entries(replacements)) {
    instanced = instanced.replaceAll(token, escapeHtml(value));
  }
  writeFileSync(path.join(genDir, `${instanceId}.html`), instanced, 'utf8');
  return `compositions/generated/${instanceId}.html`;
}

// 1. Discover episodes from series.json or demo/series/*/video.mp4
const discoveredEpisodes = discoverSeriesEpisodes();
const requestedClips =
  config.clips === 'auto' || !Array.isArray(config.clips) ? discoveredEpisodes : config.clips;

if (requestedClips.length === 0) {
  throw new Error(
    "No recorded episode videos found under demo/series/. Run 'npm run demo:series' first."
  );
}

// 2. Build timeline layout from each episode's timeline.json or VTT + ffprobe fallback
const introDur = round3(config.intro?.durationSec ?? 3.2);
const outroDur = round3(config.outro?.durationSec ?? 3.8);

let cursor = introDur;
const videoTags = [];
const bannerTags = [];
const calloutTags = [];
const clipSummary = [];
let zVideo = 10;
let zBanner = 30;
let zCallout = 50;

requestedClips.forEach((clipSpec, idx) => {
  const epDir = path.join(SERIES_DIR, clipSpec.slug);
  const srcVideo = path.join(epDir, 'video.mp4');
  if (!existsSync(srcVideo)) {
    console.warn(`[main-video] Skipping ${clipSpec.slug}: missing video.mp4`);
    return;
  }

  const timeline = readJsonIfExists(path.join(epDir, 'timeline.json'));
  const episode = readJsonIfExists(path.join(epDir, 'episode.json'));
  const vttCues = parseVttCues(path.join(epDir, 'video.vtt'));
  const assetSrc = syncClipAsset(clipSpec.slug, srcVideo);

  const trimMode = clipSpec.trimMode ?? defaults.trimMode;
  const playbackRate = clipSpec.playbackRate ?? defaults.playbackRate;
  const hasAudio = clipSpec.hasAudio ?? defaults.hasAudio;

  // Determine source total duration
  const totalSrcSec =
    timeline?.video?.durationMs != null
      ? timeline.video.durationMs / 1000
      : episode?.video?.durationSec != null
        ? episode.video.durationSec
        : probeVideoDurationSec(srcVideo);

  // Determine source trim window [mediaStartSec, mediaEndSec]
  let mediaStartSec = 0;
  let mediaEndSec = totalSrcSec;

  if (typeof clipSpec.startSec === 'number' || typeof clipSpec.endSec === 'number') {
    mediaStartSec = Math.max(0, clipSpec.startSec ?? 0);
    mediaEndSec = Math.min(totalSrcSec, clipSpec.endSec ?? totalSrcSec);
  } else {
    if (trimMode === 'gameplay') {
      if (timeline?.segments?.gameplay) {
        mediaStartSec = timeline.segments.gameplay.startMs / 1000;
        mediaEndSec = timeline.segments.gameplay.endMs / 1000;
      } else if (vttCues.length > 0) {
        // Strip per-episode intro/outro splash cards using VTT cue boundaries
        mediaStartSec = Math.max(0, vttCues[0].start - 0.25);
        mediaEndSec = Math.min(totalSrcSec, vttCues[vttCues.length - 1].end + 0.45);
      }
    }

    if (typeof clipSpec.offsetSec === 'number' && clipSpec.offsetSec > 0) {
      mediaStartSec = Math.min(mediaEndSec, mediaStartSec + clipSpec.offsetSec);
    }
  }

  const availableSrcSec = Math.max(0.5, mediaEndSec - mediaStartSec);
  const maxDur =
    typeof clipSpec.endSec === 'number' && typeof clipSpec.maxDurationSec !== 'number'
      ? 0
      : (clipSpec.maxDurationSec ?? defaults.maxDurationSec);
  const rawClipDurSec = availableSrcSec / playbackRate;
  const clipDurSec = round3(maxDur > 0 ? Math.min(rawClipDurSec, maxDur) : rawClipDurSec);
  const clipStartSec = round3(cursor);
  const clipId = `clip-${idx + 1}`;
  const audioAttrs = hasAudio ? `playsinline data-has-audio="true"` : `muted playsinline`;

  videoTags.push(
    `      <video id="${clipId}" class="clip" src="${escapeHtml(assetSrc)}" data-start="${clipStartSec}" data-duration="${clipDurSec}" data-media-start="${round3(mediaStartSec)}" data-playback-rate="${playbackRate}" data-track-index="1" ${audioAttrs} style="position:absolute;left:0;top:0;width:${W}px;height:${H}px;object-fit:contain;z-index:${zVideo++};"></video>`
  );

  // Chapter lower-third banner
  const showBanner = clipSpec.showChapterBanner ?? defaults.showChapterBanner;
  const bannerDur = round3(
    Math.min(
      clipDurSec - 0.2,
      clipSpec.chapterBannerDurationSec ?? defaults.chapterBannerDurationSec
    )
  );
  const fallbackTitle = episode?.title ?? readEpisodeTitleFromHtml(epDir, clipSpec.slug);
  const label = clipSpec.label ?? fallbackTitle;

  if (showBanner && bannerDur >= 1.2) {
    const bannerId = `banner-${idx + 1}`;
    const numStr = String(idx + 1).padStart(2, '0');
    const vars = {
      eyebrow: `${numStr} · ${config.projectName}`,
      title: label.replace(/^Episode\s+\d+\s*[—:-]\s*/i, ''),
    };
    const bannerSrc = writeInstancedScene('chapter-banner.html', bannerId, 'chapter-banner', {
      __EYEBROW__: vars.eyebrow,
      __TITLE__: vars.title,
    });
    bannerTags.push(
      `      <div id="${bannerId}" class="clip" data-composition-id="${bannerId}" data-composition-src="${bannerSrc}" data-variable-values="${escapeAttrJson(vars)}" data-start="${round3(clipStartSec + 0.15)}" data-duration="${bannerDur}" data-track-index="2" data-track-kind="graphics" data-width="${W}" data-height="${H}" style="position:absolute;inset:0;z-index:${zBanner++};"></div>`
    );
  }

  // Interaction callout overlays driven by timeline.json click/marker events (when available)
  const showCallouts = clipSpec.showCallouts ?? defaults.showCallouts;
  const maxCallouts = clipSpec.maxCalloutsPerClip ?? defaults.maxCalloutsPerClip;
  if (showCallouts && maxCallouts > 0 && Array.isArray(timeline?.events)) {
    const windowStartMs = mediaStartSec * 1000;
    const windowEndMs = windowStartMs + clipDurSec * playbackRate * 1000;
    const candidates = timeline.events
      .filter(
        (ev) =>
          (ev.kind === 'click' || ev.kind === 'marker') &&
          ev.point &&
          ev.startMs >= windowStartMs + 400 &&
          ev.startMs <= windowEndMs - 900
      )
      .slice(0, maxCallouts);

    candidates.forEach((ev, cIdx) => {
      const localSec = (ev.startMs - windowStartMs) / 1000 / playbackRate;
      const absStart = round3(clipStartSec + localSec);
      const dur = round3(Math.min(1.1, clipStartSec + clipDurSec - absStart));
      if (dur < 0.4) return;
      const mapped = mapContainPoint(timeline.viewport, ev.point.normX, ev.point.normY);
      const fxId = `fx-${idx + 1}-${cIdx + 1}`;
      const fxVars = {
        x: mapped.x,
        y: mapped.y,
        label: ev.target?.text || ev.label || '',
      };
      const fxSrc = writeInstancedScene('fx-overlay.html', fxId, 'fx-overlay');
      calloutTags.push(
        `      <div id="${fxId}" class="clip" data-composition-id="${fxId}" data-composition-src="${fxSrc}" data-variable-values="${escapeAttrJson(fxVars)}" data-start="${absStart}" data-duration="${dur}" data-track-index="3" data-track-kind="graphics" data-width="${W}" data-height="${H}" style="position:absolute;inset:0;z-index:${zCallout++};"></div>`
      );
    });
  }

  clipSummary.push(
    `  - ${clipId}: ${clipSpec.slug} [${round3(mediaStartSec)}s..${round3(mediaStartSec + clipDurSec * playbackRate)}s] -> timeline ${clipStartSec}s..${round3(clipStartSec + clipDurSec)}s (${clipDurSec}s)`
  );
  cursor = round3(cursor + clipDurSec);
});

const outroStart = round3(cursor);
const totalDuration = round3(outroStart + outroDur);

const t = config.theme ?? {};
const rootVars = [
  { id: 'bgCanvas', type: 'color', label: 'Canvas', default: t.canvas ?? '#0e1116' },
  { id: 'bgSurface', type: 'color', label: 'Surface', default: t.surface ?? '#171b22' },
  { id: 'brandColor', type: 'color', label: 'Brand', default: t.brand ?? '#4fd1c5' },
  { id: 'accentColor', type: 'color', label: 'Accent', default: t.accent ?? '#60a5fa' },
  { id: 'textColor', type: 'color', label: 'Text', default: t.text ?? '#e2e8f0' },
  { id: 'textMuted', type: 'color', label: 'Muted', default: t.textMuted ?? '#7d8896' },
];

const indexHtml = `<!DOCTYPE html>
<html lang="en" data-composition-variables='${JSON.stringify(rootVars)}'>
<head>
  <meta charset="utf-8" />
  <title>${escapeHtml(config.projectName)} — Main Demo Video</title>
  <script src="assets/gsap.min.js"></script>
  <style>
    * { box-sizing: border-box; }
    html, body { margin: 0; padding: 0; background: var(--bgCanvas, #0e1116); overflow: hidden; }
    #root { position: relative; width: ${W}px; height: ${H}px; overflow: hidden; }
    .backdrop { position: absolute; inset: 0; background: var(--bgCanvas, #0e1116); z-index: 0; }
  </style>
</head>
<body>
  <div id="root" data-composition-id="main" data-start="0" data-duration="${totalDuration}" data-width="${W}" data-height="${H}">
    <div class="backdrop"></div>
    <div id="intro" class="clip" data-composition-id="intro" data-composition-src="compositions/intro.html" data-variable-values="${escapeAttrJson(config.intro ?? {})}" data-start="0" data-duration="${introDur}" data-track-index="1" data-track-kind="graphics" data-width="${W}" data-height="${H}" style="position:absolute;inset:0;z-index:20;"></div>
${videoTags.join('\n')}
${bannerTags.join('\n')}
${calloutTags.join('\n')}
    <div id="outro" class="clip" data-composition-id="outro" data-composition-src="compositions/outro.html" data-variable-values="${escapeAttrJson(config.outro ?? {})}" data-start="${outroStart}" data-duration="${outroDur}" data-track-index="1" data-track-kind="graphics" data-width="${W}" data-height="${H}" style="position:absolute;inset:0;z-index:80;"></div>
  </div>
  <script>
    window.__timelines = window.__timelines || {};
    window.__timelines["main"] = gsap.timeline({ paused: true });
  </script>
</body>
</html>
`;

writeFileSync(path.join(PROJECT_DIR, 'index.html'), indexHtml, 'utf8');
console.log(
  `[main-video] Generated index.html (${videoTags.length} clip(s), ${calloutTags.length} callout(s), total ${totalDuration}s)\n${clipSummary.join('\n')}`
);
