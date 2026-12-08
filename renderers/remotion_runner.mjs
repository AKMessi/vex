import fs from 'node:fs/promises';
import crypto from 'node:crypto';
import {createRequire} from 'node:module';
import path from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath, pathToFileURL} from 'node:url';

const COMPOSITION_ID = 'VexAutoVisual';

const runnerDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(runnerDir, '..');

const retryPreviewNavigation = async (operation) => {
  try {
    return await operation();
  } catch (error) {
    if (!/net::ERR_(SOCKET_NOT_CONNECTED|CONNECTION_RESET|CONNECTION_REFUSED)\b/.test(error?.message)) {
      throw error;
    }
    await delay(150);
    return operation();
  }
};

const loadRemotionApis = async (nodeRoot) => {
  const requireFromRoot = createRequire(path.join(nodeRoot, 'package.json'));
  const bundlerPath = requireFromRoot.resolve('@remotion/bundler');
  const rendererPath = requireFromRoot.resolve('@remotion/renderer');
  const bundlerModule = await import(pathToFileURL(bundlerPath).href);
  const rendererModule = await import(pathToFileURL(rendererPath).href);
  return {
    bundle: bundlerModule.bundle,
    openBrowser: rendererModule.openBrowser,
    renderMedia: rendererModule.renderMedia,
    renderStill: rendererModule.renderStill,
    selectComposition: rendererModule.selectComposition,
  };
};

const parseTimeout = () => {
  const raw = String(process.env.VEX_REMOTION_TIMEOUT_MS || '').trim();
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || parsed <= 0) {
    return 30000;
  }
  return Math.max(10000, Math.round(parsed));
};

const parseConcurrency = () => {
  const raw = String(process.env.VEX_REMOTION_CONCURRENCY || '').trim();
  if (!raw) {
    return null;
  }
  const parsed = Number(raw);
  if (Number.isFinite(parsed) && parsed > 0) {
    return parsed;
  }
  return raw;
};

const parseOpenGlRenderer = () => {
  const requested = String(process.env.VEX_REMOTION_GL || '').trim().toLowerCase();
  const supported = new Set(['swangle', 'angle', 'egl', 'swiftshader', 'vulkan', 'angle-egl']);
  return supported.has(requested) ? requested : 'swangle';
};

const readJson = async (filePath) => {
  const payload = await fs.readFile(filePath, 'utf8');
  return JSON.parse(payload);
};

const writeJson = async (filePath, payload) => {
  await fs.writeFile(filePath, JSON.stringify(payload, null, 2), 'utf8');
};

const pathExists = async (filePath) => {
  try {
    await fs.access(filePath);
    return true;
  } catch {
    return false;
  }
};

const readIfPresent = async (filePath) => {
  try {
    return await fs.readFile(filePath);
  } catch (error) {
    if (error && error.code === 'ENOENT') {
      return Buffer.alloc(0);
    }
    throw error;
  }
};

const bundleFingerprint = async ({entryPoint, nodeRoot}) => {
  const runtimeModule = path.join(path.dirname(entryPoint), 'remotion_scene_graph.jsx');
  const dependencyLock = path.join(nodeRoot, 'package-lock.json');
  const packageManifest = path.join(nodeRoot, 'package.json');
  const hash = crypto.createHash('sha256');
  hash.update('vex-remotion-bundle-v2\0');
  for (const filePath of [entryPoint, runtimeModule, path.join(path.dirname(entryPoint), 'visual_motion.mjs'), path.join(path.dirname(entryPoint), 'visual_telemetry.mjs'), path.join(path.dirname(entryPoint), 'visual_fonts.mjs'), path.join(path.dirname(entryPoint), 'film_motion.mjs'), packageManifest, dependencyLock]) {
    hash.update(path.basename(filePath));
    hash.update('\0');
    hash.update(await readIfPresent(filePath));
    hash.update('\0');
  }
  return hash.digest('hex');
};

const resolveBundle = async ({
  bundle,
  entryPoint,
  nodeRoot,
  nodeModules,
  jobDir,
  bundleProgress,
  publicDir,
}) => {
  const fingerprint = await bundleFingerprint({entryPoint, nodeRoot});
  const configuredCache = String(process.env.VEX_REMOTION_BUNDLE_CACHE_DIR || '').trim();
  const cacheRoot = path.resolve(configuredCache || path.join(jobDir, '.remotion-bundle-cache'));
  const cacheTarget = path.join(cacheRoot, fingerprint);
  const markerPath = path.join(cacheTarget, 'vex_bundle_manifest.json');
  // Project media is private to this job and must never enter the shared cache.
  if (publicDir) {
    const target = await fs.mkdtemp(path.join(jobDir, '.render-bundle-'));
    try {
      const serveUrl = await buildBundle({bundle, entryPoint, nodeRoot, nodeModules, bundleProgress, target, publicDir});
      return {serveUrl, fingerprint, cacheHit: false, temporaryTarget: target};
    } catch (error) {
      await fs.rm(target, {recursive: true, force: true});
      throw error;
    }
  }
  if (await pathExists(markerPath)) {
    const marker = await readJson(markerPath).catch(() => ({}));
    if (marker.fingerprint === fingerprint && marker.version === 2) {
      bundleProgress.push(100);
      return {
        serveUrl: cacheTarget,
        fingerprint,
        cacheHit: true,
        cacheRoot,
      };
    }
  }
  if (await pathExists(cacheTarget)) {
    const resolvedTarget = path.resolve(cacheTarget);
    const resolvedRoot = `${path.resolve(cacheRoot)}${path.sep}`;
    if (!resolvedTarget.startsWith(resolvedRoot) || path.basename(resolvedTarget) !== fingerprint) {
      throw new Error('Refusing to replace an invalid Remotion bundle cache path.');
    }
    await fs.rm(resolvedTarget, {recursive: true, force: true});
  }

  await fs.mkdir(cacheRoot, {recursive: true});
  const temporaryTarget = path.join(
    cacheRoot,
    `.build-${fingerprint}-${process.pid}-${crypto.randomBytes(5).toString('hex')}`,
  );
  const generatedServeUrl = await buildBundle({bundle, entryPoint, nodeRoot, nodeModules, bundleProgress, target: temporaryTarget, publicDir: null});
  await writeJson(path.join(temporaryTarget, 'vex_bundle_manifest.json'), {
    version: 2,
    fingerprint,
    created_at: new Date().toISOString(),
  });
  try {
    await fs.rename(temporaryTarget, cacheTarget);
  } catch (error) {
    if (await pathExists(markerPath)) {
      await fs.rm(temporaryTarget, {recursive: true, force: true});
    } else {
      throw error;
    }
  }
  return {
    serveUrl: cacheTarget,
    generatedServeUrl,
    fingerprint,
    cacheHit: false,
    cacheRoot,
  };
};

const buildBundle = ({bundle, entryPoint, nodeRoot, nodeModules, bundleProgress, target, publicDir}) => bundle({
  entryPoint,
  rootDir: nodeRoot,
  outDir: target,
  publicDir,
  onProgress: (progress) => bundleProgress.push(Math.round(progress)),
  webpackOverride: (config) => ({
    ...config,
    resolve: {...config.resolve, modules: [nodeModules, ...(config.resolve?.modules || [])]},
  }),
});

const videoEncoding = (request) => {
  const format = request.video_format;
  const quality = request.video_quality;
  const crf = {draft: 26, standard: 18, high: 14}[quality];
  if (format === 'mp4') return {codec: 'h264', pixel_format: 'yuv420p', filename: 'final.mp4', crf};
  if (format === 'webm') return {codec: 'vp9', pixel_format: 'yuv420p', filename: 'final.webm', crf: crf + 7};
  if (format === 'mov') return {codec: 'prores', pixel_format: 'yuv422p10le', filename: 'final.mov',
    prores_profile: {draft: 'proxy', standard: 'standard', high: 'hq'}[quality]};
  if (format === 'gif') return {codec: 'gif', filename: 'final.gif'};
  throw new Error(`Unsupported full-video format: ${format}`);
};

const parseRenderMode = (request) => {
  const mode = String(request.render_mode || 'final').trim().toLowerCase();
  return new Set(['final', 'preview', 'stills', 'video', 'audio', 'video_ranges', 'project_stills']).has(mode) ? mode : 'final';
};

const videoRanges = (request, duration) => {
  const ranges = request.frame_ranges;
  if (request.video_format !== 'mp4' || !Array.isArray(ranges) || ranges.length < 1 || ranges.length > 3) {
    throw new Error('Shot-range output requires one to three MP4 frame ranges.');
  }
  let previousEnd = 0;
  for (const range of ranges) {
    if (!Array.isArray(range) || range.length !== 2 || !range.every(Number.isInteger)
      || range[0] < previousEnd || range[0] >= range[1] || range[1] > duration) {
      throw new Error('Shot ranges must be ordered, disjoint, and within the composition.');
    }
    previousEnd = range[1];
  }
  return ranges;
};

const shotKeyframes = (timeline, start = 0, end = timeline.duration_frames) => {
  const boundaries = timeline.scenes.map((scene) => scene.start_frame);
  if (boundaries.length > 128 || boundaries.some((frame) => !Number.isInteger(frame))) return undefined;
  const times = boundaries.filter((frame) => frame > start && frame < end)
    .map((frame) => ((frame - start) / timeline.fps).toFixed(9));
  if (!times.length) return undefined;
  return ({args}) => {
    // The stitcher may only mux audio and already-encoded picture.
    if (!args.includes('libx264')) return args;
    return [...args.slice(0, -1), '-force_key_frames', times.join(','), args.at(-1)];
  };
};

const previewScale = (request) => {
  const value = Number(request.preview_scale);
  return Number.isFinite(value) ? Math.max(0.25, Math.min(1, value)) : 0.5;
};

const stillFractions = (request) => {
  const source = Array.isArray(request.sample_fractions)
    ? request.sample_fractions
    : [0.08, 0.42, 0.82];
  return [...new Set(source
    .map((value) => Number(value))
    .filter((value) => Number.isFinite(value))
    .map((value) => Math.max(0, Math.min(1, value)).toFixed(4)))]
    .map(Number)
    .slice(0, 12);
};

const safeCandidateId = (value, index) => {
  const cleaned = String(value || '')
    .replace(/[^A-Za-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 80);
  return cleaned || `candidate_${String(index + 1).padStart(2, '0')}`;
};

const main = async () => {
  const jobDirArg = process.argv[2];
  if (!jobDirArg) {
    throw new Error('Usage: node remotion_runner.mjs <job-dir>');
  }

  const jobDir = path.resolve(jobDirArg);
  const nodeRoot = path.resolve(process.env.VEX_REMOTION_NODE_ROOT || repoRoot);
  const entryPoint = path.join(jobDir, 'entry.jsx');
  const inputPropsPath = path.join(jobDir, 'input_props.json');
  const requestPath = path.join(jobDir, 'render_request.json');
  const resultPath = path.join(jobDir, 'remotion_result.json');
  const nodeModules = path.join(nodeRoot, 'node_modules');
  const timeoutInMilliseconds = parseTimeout();
  const concurrency = parseConcurrency();
  const openGlRenderer = parseOpenGlRenderer();
  const bundleProgress = [];
  const renderProgress = [];
  const browserLogs = [];

  const savedProps = await readJson(inputPropsPath);
  const request = await readJson(requestPath).catch(() => ({}));
  const renderMode = parseRenderMode(request);
  const audioOnly = renderMode === 'audio';
  const inputProps = audioOnly ? {...savedProps, audioOnly: true} : savedProps;
  const projectStills = renderMode === 'project_stills';
  const rangeVideo = renderMode === 'video_ranges';
  const fullVideo = renderMode === 'video' || audioOnly || rangeVideo || projectStills;
  const candidateBatchFile = String(request.candidate_input_props_file || '').trim();
  const candidateBatchPath = candidateBatchFile
    ? path.join(jobDir, path.basename(candidateBatchFile))
    : null;
  const candidateBatchPayload = candidateBatchPath
    ? await readJson(candidateBatchPath)
    : [];
  const candidateBatch = Array.isArray(candidateBatchPayload)
    ? candidateBatchPayload.slice(0, projectStills ? 2 : 8)
    : [];
  const projectVariants = projectStills ? candidateBatch : [];
  const timelineHasAudio = ({audio}) => Boolean(audio.narration || audio.music || audio.voice_clips?.length || audio.tracks?.some(track => track.clips.length));
  const hasAudio = fullVideo && timelineHasAudio(inputProps.timeline);
  const hasProjectMedia = fullVideo && [inputProps, ...projectVariants.map((item) => item.input_props)]
    .some(({timeline}) => timelineHasAudio(timeline) || timeline.overlays?.length
      || timeline.scenes.some((scene) => scene.media));
  const compositionId = fullVideo ? 'VexGeneratedVideo' : COMPOSITION_ID;
  const requestedMediaContract = request.media_contract && typeof request.media_contract === 'object'
    ? request.media_contract
    : {};
  const transparent = renderMode === 'final' && request.transparent === true;
  let mediaContract = renderMode === 'preview'
    ? {
      version: 'vex-remotion-media-contract-v1',
      codec: 'h264',
      pixel_format: 'yuv420p',
      encoded_pixel_format: 'yuv420p',
      prores_profile: null,
      color_space: 'bt709',
      color_primaries: null,
      color_transfer: null,
      color_range: 'tv',
      image_format: 'png',
      has_alpha: false,
      filename: 'visual.mp4',
    }
    : {
      version: 'vex-remotion-media-contract-v1',
      codec: 'prores',
      pixel_format: transparent ? 'yuva444p10le' : 'yuv422p10le',
      encoded_pixel_format: transparent ? 'yuva444p12le' : 'yuv422p10le',
      prores_profile: transparent ? '4444' : 'hq',
      color_space: 'bt709',
      color_primaries: 'bt709',
      color_transfer: 'bt709',
      color_range: 'tv',
      image_format: 'png',
      has_alpha: transparent,
      filename: 'visual.mov',
    };
  if (audioOnly) {
    mediaContract = {codec: 'wav', filename: 'mix.wav'};
  } else if (fullVideo) {
    mediaContract = {image_format: 'png', color_space: 'bt709', ...videoEncoding(request)};
  }
  const contractKeys = [
    'version',
    'codec',
    'pixel_format',
    'encoded_pixel_format',
    'prores_profile',
    'color_space',
    'color_primaries',
    'color_transfer',
    'color_range',
    'image_format',
    'has_alpha',
    'filename',
  ];
  const mismatches = contractKeys.filter(
    (key) => requestedMediaContract[key] !== undefined
      && requestedMediaContract[key] !== mediaContract[key],
  );
  if (mismatches.length) {
    throw new Error(`Remotion media contract mismatch: ${mismatches.join(', ')}`);
  }
  const outputLocation = path.join(jobDir, mediaContract.filename);
  const {
    bundle,
    openBrowser,
    renderMedia,
    renderStill,
    selectComposition,
  } = await loadRemotionApis(nodeRoot);
  const bundleResolution = await resolveBundle({
    bundle,
    entryPoint,
    nodeRoot,
    nodeModules,
    jobDir,
    bundleProgress,
    publicDir: hasProjectMedia ? path.join(jobDir, 'public') : null,
  });
  const serveUrl = bundleResolution.serveUrl;

  const browserExecutable = String(
    process.env.REMOTION_BROWSER_EXECUTABLE || '',
  ).trim();
  const browserOptions = browserExecutable
    ? {browserExecutable}
    : {};
  const chromiumOptions = {gl: openGlRenderer};
  let browser;
  let composition;
  let stillFramePaths = [];
  let candidateStillResults = [];
  const renderedRanges = [];
  try {
    browser = await openBrowser('chrome', {chromiumOptions, logLevel: 'warn', ...browserOptions});
    if (renderMode === 'stills') {
      const outputDir = path.join(jobDir, 'remotion_preview_frames');
      await fs.mkdir(outputDir, {recursive: true});
      const fractions = stillFractions(request);
      stillFramePaths = [];
      const renderItems = candidateBatch.length
        ? candidateBatch
        : [{candidate_id: 'primary', input_props: inputProps}];
      candidateStillResults = [];
      for (let candidateIndex = 0; candidateIndex < renderItems.length; candidateIndex += 1) {
        const renderItem = renderItems[candidateIndex] || {};
        const candidateId = safeCandidateId(renderItem.candidate_id, candidateIndex);
        const candidateInputProps = renderItem.input_props || inputProps;
        const candidateComposition = await selectComposition({
          serveUrl,
          id: compositionId,
          inputProps: candidateInputProps,
          logLevel: 'warn',
          timeoutInMilliseconds,
          chromiumOptions,
          puppeteerInstance: browser,
          ...browserOptions,
        });
        composition = composition || candidateComposition;
        const candidateOutputDir = path.join(outputDir, candidateId);
        await fs.mkdir(candidateOutputDir, {recursive: true});
        const candidateFrames = [];
        const logStart = browserLogs.length;
        for (let frameIndex = 0; frameIndex < fractions.length; frameIndex += 1) {
          const fraction = fractions[frameIndex];
          const frame = Math.max(
            0,
            Math.min(
              candidateComposition.durationInFrames - 1,
              Math.round((candidateComposition.durationInFrames - 1) * fraction),
            ),
          );
          const output = path.join(
            candidateOutputDir,
            `frame_${String(frameIndex + 1).padStart(2, '0')}_${String(Math.round(fraction * 100)).padStart(2, '0')}.png`,
          );
          await renderStill({
            serveUrl,
            composition: candidateComposition,
            output,
            frame,
            inputProps: candidateInputProps,
            imageFormat: 'png',
            logLevel: 'warn',
            overwrite: true,
            timeoutInMilliseconds,
            chromiumOptions,
            puppeteerInstance: browser,
            onBrowserLog: (log) => {
              browserLogs.push({
                type: log.type,
                text: log.text,
                stackTrace: log.stackTrace,
              });
            },
            ...browserOptions,
          });
          candidateFrames.push(output);
          stillFramePaths.push(output);
        }
        candidateStillResults.push({
          candidate_id: candidateId,
          width: candidateComposition.width,
          height: candidateComposition.height,
          fps: candidateComposition.fps,
          duration_in_frames: candidateComposition.durationInFrames,
          frame_paths: candidateFrames,
          browser_logs: browserLogs.slice(logStart),
        });
      }
    } else {
      const selectProject = (props) => selectComposition({
        serveUrl, id: compositionId, inputProps: props, logLevel: 'warn', timeoutInMilliseconds,
        chromiumOptions, puppeteerInstance: browser, ...browserOptions,
      });
      if (projectStills) {
        const renderItems = projectVariants.length ? projectVariants : [{input_props: inputProps}];
        const frames = request.frames;
        const directory = path.join(jobDir, 'remotion_preview_frames');
        for (const [index, item] of renderItems.entries()) {
          const props = item.input_props;
          const variant = await retryPreviewNavigation(() => selectProject(props));
          composition = composition || variant;
          if (!Array.isArray(frames) || frames.length === 0 || frames.length > 12
            || frames.some((frame) => !Number.isInteger(frame) || frame < 0 || frame >= variant.durationInFrames)) {
            throw new Error('Invalid project preview frames.');
          }
          const target = projectVariants.length
            ? path.join(directory, safeCandidateId(item.candidate_id, index))
            : directory;
          await fs.mkdir(target, {recursive: true});
          for (const frame of new Set(frames)) {
            const output = path.join(target, 'frame_' + String(frame).padStart(8, '0') + '.png');
            await retryPreviewNavigation(() => renderStill({
              serveUrl, composition: variant, output, frame, inputProps: props,
              imageFormat: 'png', overwrite: true,
              scale: Math.min(1, 960 / Math.max(variant.width, variant.height)),
              logLevel: 'warn',
              timeoutInMilliseconds, chromiumOptions, puppeteerInstance: browser, ...browserOptions,
            }));
            stillFramePaths.push(output);
          }
        }
      } else {
        composition = await selectProject(inputProps);
        const renders = rangeVideo
          ? videoRanges(request, composition.durationInFrames).map(([start, end], index) => ({
              start, end, frameRange: [start, end - 1], outputLocation: path.join(jobDir, 'shot-ranges', index + '.mp4'),
            }))
          : [{outputLocation}];
        if (rangeVideo) await fs.mkdir(path.join(jobDir, 'shot-ranges'), {recursive: true});
        for (const render of renders) {
          await renderMedia({
            serveUrl,
            composition,
            codec: mediaContract.codec,
            outputLocation: render.outputLocation,
            frameRange: render.frameRange,
            inputProps,
            muted: rangeVideo || !hasAudio || mediaContract.codec === 'gif',
            enforceAudioTrack: false,
            imageFormat: mediaContract.image_format,
            pixelFormat: mediaContract.pixel_format,
            proResProfile: mediaContract.prores_profile || undefined,
            colorSpace: mediaContract.color_space,
            scale: renderMode === 'preview' ? previewScale(request) : 1,
            crf: renderMode === 'preview' ? 22 : mediaContract.crf,
            ffmpegOverride: (renderMode === 'video' || rangeVideo) && mediaContract.codec === 'h264'
              ? shotKeyframes(inputProps.timeline, render.start, render.end)
              : undefined,
            logLevel: 'warn',
            overwrite: true,
            timeoutInMilliseconds,
            concurrency,
            chromiumOptions,
            puppeteerInstance: browser,
            onBrowserLog: (log) => {
              browserLogs.push({
                type: log.type,
                text: log.text,
                stackTrace: log.stackTrace,
              });
            },
            onProgress: (progress) => {
              renderProgress.push({
                progress: Number(progress.progress || 0),
                renderedFrames: progress.renderedFrames ?? null,
                encodedFrames: progress.encodedFrames ?? null,
                stitchStage: progress.stitchStage ?? null,
              });
            },
            ...browserOptions,
          });
          if (rangeVideo) renderedRanges.push({start: render.start, end: render.end});
        }
      }
    }
  } finally {
    try {
      await browser?.close({silent: true});
    } finally {
      if (bundleResolution.temporaryTarget) {
        await fs.rm(bundleResolution.temporaryTarget, {recursive: true, force: true});
      }
    }
  }

  await writeJson(resultPath, {
    ok: true,
    composition_id: composition.id,
    width: composition.width,
    height: composition.height,
    fps: composition.fps,
    duration_in_frames: composition.durationInFrames,
    output_location: (renderMode === 'stills' || projectStills || rangeVideo) ? null : outputLocation,
    rendered_ranges: renderedRanges,
    still_frame_paths: stillFramePaths,
    candidate_stills: candidateStillResults,
    render_mode: renderMode,
    preview_scale: renderMode === 'preview' ? previewScale(request) : 1,
    media_contract: mediaContract,
    serve_url: bundleResolution.temporaryTarget ? null : serveUrl,
    bundle_fingerprint: bundleResolution.fingerprint,
    bundle_cache_hit: bundleResolution.cacheHit,
    bundle_cache_root: bundleResolution.cacheRoot,
    bundle_progress: bundleProgress,
    render_progress_samples: renderProgress.slice(-20),
    browser_logs: browserLogs.slice(-40),
    concurrency,
    open_gl_renderer: openGlRenderer,
  });
};

main().catch(async (error) => {
  const jobDirArg = process.argv[2];
  if (jobDirArg) {
    const jobDir = path.resolve(jobDirArg);
    await writeJson(path.join(jobDir, 'remotion_result.json'), {
      ok: false,
      error: error && error.stack ? String(error.stack) : String(error),
    }).catch(() => {});
  }
  console.error(error && error.stack ? error.stack : error);
  process.exit(1);
});
