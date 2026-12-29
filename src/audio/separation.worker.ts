/**
 * Dedicated Web Worker for non-blocking vocal separation.
 *
 * Why separation runs in a Worker:
 * Both ONNX Runtime Web (WebGPU/WASM) and even heavy DSP math can stall the
 * 60 fps canvas / mic AudioWorklet loop if executed on the main UI thread.
 * Running inside a Worker keeps UI animations silky-smooth and lets `dispose()`
 * explicitly call `await session.release()` before `worker.terminate()` so
 * large WebGPU buffers and WASM heaps are promptly reclaimed.
 */

import type {
  AudioChunk,
  ModelLoadProgress,
  SeparatedChunk,
  SeparationModelId,
} from '../types/karaoke';
import type { DeviceProfile } from './deviceProfile';
import type { GpuUnet } from './gpuUnet';
import { setMdxModelFrames } from './mdxModelPatch';
import {
  DEFAULT_MDX_VOC_FT_URLS,
  MDX_COMPENSATE,
  MDX_DEFAULT_OVERLAP,
  MDX_DIM_F,
  MDX_DIM_T,
  MDX_SAMPLE_RATE,
  mdxStftForward,
  mdxStftInverse,
  mdxWindowSamples,
  resampleStereo,
  runMdxSegmented,
} from './mdxStft';
import { downsampleStereoTo16kMono } from './overlapAdd';
import {
  ROFORMER_DEFAULT_OVERLAP,
  ROFORMER_DIM_T,
  ROFORMER_FEATURES,
  ROFORMER_SAMPLE_RATE,
  roformerApplyComplexMaskAndIstft,
  roformerStftForward,
  runRoformerSegmented,
} from './roformerStft';

const DOWNLOAD_PROGRESS_THROTTLE_MS = 100;
const MODEL_CACHE_NAME = 'mikrofun-models-v1';
const UNKNOWN_SIZE_BUFFER_BYTES = 8 * 1024 * 1024;

/** Requests posted from `ChunkSeparator` to this worker. */
export type SeparationWorkerRequest =
  | {
      readonly type: 'init';
      readonly requestId: number;
      readonly modelId: SeparationModelId;
      readonly modelUrl?: string;
      readonly preferWebGpu: boolean;
      /** Preferred MDX window length in STFT frames (default: 256). */
      readonly mdxFrames?: number;
      /** Engine to use when `preferWebGpu` is set (default: ONNX Runtime). */
      readonly gpuEngine?: DeviceProfile['gpuEngine'];
    }
  | {
      readonly type: 'separate';
      readonly requestId: number;
      readonly chunk: AudioChunk;
    }
  | {
      readonly type: 'dispose';
      readonly requestId: number;
    };

/** Responses posted back to `ChunkSeparator` on the main thread. */
export type SeparationWorkerResponse =
  | {
      readonly type: 'init-progress';
      readonly requestId: number;
      readonly progress: ModelLoadProgress;
    }
  | {
      readonly type: 'init-ok';
      readonly requestId: number;
      readonly activeModelId: SeparationModelId;
      readonly executionProvider: 'webgpu' | 'wasm' | 'dsp';
      readonly isPreviewDsp: boolean;
      readonly note?: string;
    }
  | {
      readonly type: 'separated';
      readonly requestId: number;
      readonly result: SeparatedChunk;
    }
  | {
      readonly type: 'disposed';
      readonly requestId: number;
    }
  | {
      readonly type: 'error';
      readonly requestId: number;
      readonly message: string;
    };

interface MinimalWorkerScope {
  onmessage: ((event: MessageEvent<SeparationWorkerRequest>) => void) | null;
  postMessage(message: SeparationWorkerResponse, transfer?: Transferable[]): void;
}

interface OrtTensorLike {
  readonly data: Float32Array | ArrayLike<number>;
  readonly dims: readonly number[];
  dispose?(): void;
}

interface OrtValueMetadataLike {
  readonly name?: string;
  readonly isTensor?: boolean;
  readonly shape?: readonly (number | string)[];
}

interface OrtSessionLike {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  readonly inputMetadata?: readonly OrtValueMetadataLike[] | Record<string, OrtValueMetadataLike>;
  run(feeds: Record<string, OrtTensorLike>): Promise<Record<string, OrtTensorLike>>;
  release(): Promise<void>;
}

type OnnxModelArch = 'mdx-4d' | 'roformer-stft' | 'waveform-3d';

const workerScope = globalThis as unknown as MinimalWorkerScope;

let activeModelId: SeparationModelId = 'dsp-midside';
let activeOnnxArch: OnnxModelArch = 'waveform-3d';
let activeModelUrl: string | null = null;
let activeProvider: 'webgpu' | 'wasm' = 'wasm';
let activeMdxFrames = MDX_DIM_T;
let ortSession: OrtSessionLike | null = null;
/** Set instead of `ortSession` while our own GPU engine runs the MDX model. */
let gpuModel: GpuUnet | null = null;
let ortTensorCtor: (new (type: 'float32', data: Float32Array, dims: readonly number[]) => OrtTensorLike) | null = null;

function formatMegabytes(bytes: number): string {
  return (bytes / (1024 * 1024)).toFixed(1);
}

function buildDownloadMessage(loadedBytes: number, totalBytes?: number, percent?: number): string {
  if (totalBytes !== undefined && percent !== undefined) {
    return `Downloading vocal-removal model… ${formatMegabytes(loadedBytes)} / ${formatMegabytes(totalBytes)} MB (${percent}%)`;
  }
  if (loadedBytes > 0) {
    return `Downloading vocal-removal model… ${formatMegabytes(loadedBytes)} MB`;
  }
  return 'Downloading vocal-removal model…';
}

function postInitProgress(requestId: number, progress: ModelLoadProgress): void {
  workerScope.postMessage({
    type: 'init-progress',
    requestId,
    progress,
  });
}

function resolveCandidateUrls(primaryUrl: string): readonly string[] {
  if (DEFAULT_MDX_VOC_FT_URLS.includes(primaryUrl)) {
    return [primaryUrl, ...DEFAULT_MDX_VOC_FT_URLS.filter((u) => u !== primaryUrl)];
  }
  return [primaryUrl];
}

async function openModelCache(): Promise<Cache | null> {
  if (typeof caches === 'undefined') {
    return null;
  }
  try {
    return await caches.open(MODEL_CACHE_NAME);
  } catch {
    return null;
  }
}

async function tryReadFromModelCache(
  cache: Cache | null,
  urls: readonly string[]
): Promise<Uint8Array | null> {
  if (!cache) {
    return null;
  }
  for (const url of urls) {
    try {
      const hit = await cache.match(url);
      if (hit && hit.ok) {
        const buffer = await hit.arrayBuffer();
        if (buffer.byteLength > 0) {
          return new Uint8Array(buffer);
        }
      }
    } catch {
      // Ignore corrupt or inaccessible cache entries and fall back to network.
    }
  }
  return null;
}

async function tryStoreInModelCache(
  cache: Cache | null,
  cacheKeyUrl: string,
  modelBytes: Uint8Array
): Promise<void> {
  if (!cache) {
    return;
  }
  try {
    const response = new Response(modelBytes as Uint8Array<ArrayBuffer>, {
      status: 200,
      headers: {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(modelBytes.byteLength),
      },
    });
    await cache.put(cacheKeyUrl, response);
  } catch {
    // Cache API quota exceeded or opaque origin — keep running from in-memory bytes.
  }
}

async function fetchSingleUrlWithProgress(
  requestId: number,
  modelUrl: string
): Promise<Uint8Array> {
  const response = await fetch(modelUrl);
  if (!response.ok) {
    throw new Error(`Failed to download ONNX model from ${modelUrl} (HTTP ${response.status}).`);
  }

  const contentLengthHeader = response.headers.get('content-length');
  const parsedTotal = contentLengthHeader ? Number.parseInt(contentLengthHeader, 10) : Number.NaN;
  const totalBytes = Number.isFinite(parsedTotal) && parsedTotal > 0 ? parsedTotal : undefined;

  postInitProgress(requestId, {
    phase: 'downloading',
    loadedBytes: 0,
    ...(totalBytes !== undefined ? { totalBytes, percent: 0 } : {}),
    message: buildDownloadMessage(0, totalBytes, totalBytes !== undefined ? 0 : undefined),
  });

  if (!response.body) {
    const arrayBuffer = await response.arrayBuffer();
    const modelBytes = new Uint8Array(arrayBuffer);
    const resolvedTotal = totalBytes ?? modelBytes.byteLength;
    postInitProgress(requestId, {
      phase: 'downloading',
      loadedBytes: modelBytes.byteLength,
      totalBytes: resolvedTotal,
      percent: 100,
      message: buildDownloadMessage(modelBytes.byteLength, resolvedTotal, 100),
    });
    return modelBytes;
  }

  const reader = response.body.getReader();
  // Fill one buffer in place: collecting chunks and joining them would briefly hold the model twice.
  let modelBytes = new Uint8Array(totalBytes ?? UNKNOWN_SIZE_BUFFER_BYTES);
  let loadedBytes = 0;
  let lastEmitMs = performance.now();
  let lastEmittedBytes = 0;

  for (;;) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    if (!value || value.byteLength === 0) {
      continue;
    }
    if (loadedBytes + value.byteLength > modelBytes.byteLength) {
      const grown = new Uint8Array(Math.max(modelBytes.byteLength * 2, loadedBytes + value.byteLength));
      grown.set(modelBytes.subarray(0, loadedBytes));
      modelBytes = grown;
    }
    modelBytes.set(value, loadedBytes);
    loadedBytes += value.byteLength;

    const now = performance.now();
    if (now - lastEmitMs >= DOWNLOAD_PROGRESS_THROTTLE_MS) {
      const percent =
        totalBytes !== undefined ? Math.min(100, Math.round((loadedBytes / totalBytes) * 100)) : undefined;
      postInitProgress(requestId, {
        phase: 'downloading',
        loadedBytes,
        ...(totalBytes !== undefined ? { totalBytes } : {}),
        ...(percent !== undefined ? { percent } : {}),
        message: buildDownloadMessage(loadedBytes, totalBytes, percent),
      });
      lastEmitMs = now;
      lastEmittedBytes = loadedBytes;
    }
  }

  if (loadedBytes > lastEmittedBytes) {
    const resolvedTotal = totalBytes ?? loadedBytes;
    const percent =
      resolvedTotal > 0 ? Math.min(100, Math.round((loadedBytes / resolvedTotal) * 100)) : 100;
    postInitProgress(requestId, {
      phase: 'downloading',
      loadedBytes,
      totalBytes: resolvedTotal,
      percent,
      message: buildDownloadMessage(loadedBytes, resolvedTotal, percent),
    });
  }

  return loadedBytes === modelBytes.byteLength ? modelBytes : modelBytes.slice(0, loadedBytes);
}

/**
 * Load ONNX model bytes from local Cache API (`mikrofun-models-v1`) on hit, or
 * stream-download with progress across primary + mirror fallback URLs and persist to Cache API.
 */
async function loadModelBytesWithCacheAndMirrors(
  requestId: number,
  primaryUrl: string
): Promise<Uint8Array> {
  const candidates = resolveCandidateUrls(primaryUrl);
  const cache = await openModelCache();
  const cachedBytes = await tryReadFromModelCache(cache, candidates);

  if (cachedBytes) {
    postInitProgress(requestId, {
      phase: 'downloading',
      loadedBytes: cachedBytes.byteLength,
      totalBytes: cachedBytes.byteLength,
      percent: 100,
      message: `Loaded vocal-removal model from local cache (${formatMegabytes(cachedBytes.byteLength)} MB)`,
    });
    return cachedBytes;
  }

  let lastError: Error | null = null;
  for (const url of candidates) {
    try {
      const downloaded = await fetchSingleUrlWithProgress(requestId, url);
      await tryStoreInModelCache(cache, primaryUrl, downloaded);
      return downloaded;
    } catch (error) {
      lastError = error instanceof Error ? error : new Error(`Failed to fetch model from ${url}.`);
    }
  }

  throw lastError ?? new Error(`Failed to download ONNX model from ${primaryUrl}.`);
}

function getFirstInputShape(session: OrtSessionLike): readonly (number | string)[] | undefined {
  const meta = session.inputMetadata;
  if (!meta) {
    return undefined;
  }
  if (Array.isArray(meta)) {
    const first = meta[0] as OrtValueMetadataLike | undefined;
    return first?.shape;
  }
  const inputName = session.inputNames[0];
  if (!inputName) {
    return undefined;
  }
  const entry = (meta as Record<string, OrtValueMetadataLike | undefined>)[inputName];
  return entry?.shape;
}

function detectOnnxArchitecture(session: OrtSessionLike, modelId: SeparationModelId): OnnxModelArch {
  const shape = getFirstInputShape(session);
  if (shape) {
    if (
      shape.length === 4 &&
      shape[1] === 4 &&
      shape[2] === MDX_DIM_F &&
      (shape[3] === MDX_DIM_T || shape[3] === activeMdxFrames)
    ) {
      return 'mdx-4d';
    }
    if (
      shape.length === 3 &&
      shape[1] === ROFORMER_DIM_T &&
      shape[2] === ROFORMER_FEATURES
    ) {
      return 'roformer-stft';
    }
  }
  if (modelId === 'roformer-webgpu') {
    return 'roformer-stft';
  }
  if (modelId === 'mdx-voc-ft-webgpu' || modelId === 'mdx-karaoke-webgpu') {
    return 'mdx-4d';
  }
  return 'waveform-3d';
}

/**
 * Instant Mid/Side stereo DSP separation (`mid = (L+R)/2`, `side = (L-R)/2`).
 * Used as a zero-download preview fallback when no ONNX model URL is attached.
 */
function runMidSideDsp(chunk: AudioChunk, modelId: SeparationModelId): SeparatedChunk {
  const startMs = performance.now();
  const n = Math.min(chunk.left.length, chunk.right.length);
  const instrumentalLeft = new Float32Array(n);
  const instrumentalRight = new Float32Array(n);
  const vocalLeft = new Float32Array(n);
  const vocalRight = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const l = chunk.left[i] ?? 0;
    const r = chunk.right[i] ?? 0;
    const mid = 0.5 * (l + r);
    const side = 0.5 * (l - r);
    vocalLeft[i] = mid;
    vocalRight[i] = mid;
    instrumentalLeft[i] = side;
    instrumentalRight[i] = -side;
  }

  const vocalMono16k = downsampleStereoTo16kMono(vocalLeft, vocalRight, chunk.sampleRate);
  return {
    index: chunk.index,
    startSec: chunk.startSec,
    durationSec: chunk.durationSec,
    sampleRate: chunk.sampleRate,
    instrumentalLeft,
    instrumentalRight,
    vocalLeft,
    vocalRight,
    vocalMono16k,
    modelId,
    inferenceMs: performance.now() - startMs,
  };
}

/**
 * Free a large buffer right away. Dropping the last reference is not enough on phones: the tab can
 * hit its memory limit before the garbage collector gets around to it.
 */
function freeBuffer(bytes: Uint8Array): void {
  const { port1, port2 } = new MessageChannel();
  port1.postMessage(null, [bytes.buffer as ArrayBuffer]);
  port1.close();
  port2.close();
}

/**
 * Load ONNX Runtime. The CPU-only build is half the download, and unlike the WebGPU build it does
 * not exhaust memory in Safari.
 */
async function loadOrt(webGpu: boolean): Promise<typeof import('onnxruntime-web')> {
  const ort = webGpu ? await import('onnxruntime-web') : await import('onnxruntime-web/wasm');
  // Single-threaded WASM avoids SharedArrayBuffer errors on static hosts without COOP/COEP headers (e.g. GitHub Pages).
  ort.env.wasm.numThreads = 1;
  return ort;
}

async function releaseSession(): Promise<void> {
  gpuModel?.destroy();
  gpuModel = null;
  if (!ortSession) {
    return;
  }
  try {
    await ortSession.release();
  } finally {
    ortSession = null;
    ortTensorCtor = null;
    activeOnnxArch = 'waveform-3d';
  }
}

async function handleInit(
  requestId: number,
  modelId: SeparationModelId,
  modelUrl: string | undefined,
  preferWebGpu: boolean,
  mdxFrames: number,
  gpuEngine: DeviceProfile['gpuEngine']
): Promise<void> {
  await releaseSession();

  if (modelId === 'dsp-midside' || modelId === 'preseparated-demo' || !modelUrl) {
    activeModelId = 'dsp-midside';
    postInitProgress(requestId, {
      phase: 'ready',
      loadedBytes: 0,
      percent: 100,
      executionProvider: 'dsp',
      message: 'Mid/Side preview DSP ready.',
    });
    workerScope.postMessage({
      type: 'init-ok',
      requestId,
      activeModelId,
      executionProvider: 'dsp',
      isPreviewDsp: true,
      note: modelUrl
        ? undefined
        : 'Preview-only Mid/Side DSP active (attach an ONNX model URL for neural WebGPU separation).',
    });
    return;
  }

  const modelBytes = await loadModelBytesWithCacheAndMirrors(requestId, modelUrl);
  let chosenProvider: 'webgpu' | 'wasm' = 'wasm';
  let gpuProblem: string | undefined;
  const announceCompiling = (provider: 'webgpu' | 'wasm'): void =>
    postInitProgress(requestId, {
      phase: 'compiling',
      loadedBytes: modelBytes.byteLength,
      totalBytes: modelBytes.byteLength,
      percent: 100,
      executionProvider: provider,
      message:
        provider === 'webgpu'
          ? 'Compiling WebGPU vocal-removal model…'
          : 'Initializing WASM vocal-removal model…',
    });

  const isMdx = modelId === 'mdx-voc-ft-webgpu';
  const useBuiltinGpu = preferWebGpu && gpuEngine === 'builtin';
  if (useBuiltinGpu && isMdx) {
    announceCompiling('webgpu');
    try {
      await startGpuModel(modelBytes, mdxFrames);
      chosenProvider = 'webgpu';
    } catch (error) {
      // The CPU still works, just slowly.
      gpuProblem = error instanceof Error ? error.message : String(error);
    }
  }

  if (!gpuModel) {
    activeMdxFrames =
      isMdx && mdxFrames !== MDX_DIM_T ? setMdxModelFrames(modelBytes, mdxFrames) : MDX_DIM_T;
    const tryOrtGpu = preferWebGpu && !useBuiltinGpu;
    const ort = await loadOrt(tryOrtGpu);
    for (const provider of tryOrtGpu ? (['webgpu', 'wasm'] as const) : (['wasm'] as const)) {
      announceCompiling(provider);
      try {
        const session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: [provider],
        });
        ortSession = session as unknown as OrtSessionLike;
        ortTensorCtor = ort.Tensor as unknown as typeof ortTensorCtor;
        activeOnnxArch = detectOnnxArchitecture(ortSession, modelId);
        chosenProvider = provider;
        break;
      } catch {
        if (provider === 'wasm') {
          throw new Error(`Failed to initialize ONNX model '${modelId}' from ${modelUrl}.`);
        }
      }
    }
  }
  activeModelId = modelId;
  activeModelUrl = modelUrl;
  activeProvider = chosenProvider;

  const modelSize = modelBytes.byteLength;
  freeBuffer(modelBytes);
  postInitProgress(requestId, {
    phase: 'ready',
    loadedBytes: modelSize,
    totalBytes: modelSize,
    percent: 100,
    executionProvider: chosenProvider,
    message:
      chosenProvider === 'webgpu'
        ? 'WebGPU vocal-removal model ready.'
        : 'WASM vocal-removal model ready.',
  });

  workerScope.postMessage({
    type: 'init-ok',
    requestId,
    activeModelId,
    executionProvider: chosenProvider,
    isPreviewDsp: false,
    ...(gpuProblem !== undefined ? { note: gpuProblem } : {}),
  });
}

/** Load the MDX model into our own GPU engine. Leaves `modelBytes` untouched. */
async function startGpuModel(modelBytes: Uint8Array, frames: number): Promise<void> {
  const { GpuUnet } = await import('./gpuUnet');
  gpuModel = await GpuUnet.create(modelBytes, MDX_DIM_F, frames);
  activeMdxFrames = frames;
  activeOnnxArch = 'mdx-4d';
}

/** Runs one MDX spectrogram window, `[4][frequencies][frames]` in and out. */
type SpectrogramModel = (spectrogram: Float32Array) => Promise<Float32Array>;

function ortSpectrogramModel(
  session: OrtSessionLike,
  TensorCtor: NonNullable<typeof ortTensorCtor>,
  inputName: string,
  outputName: string
): SpectrogramModel {
  return async (spectrogram) => {
    const inputTensor = new TensorCtor('float32', spectrogram, [1, 4, MDX_DIM_F, activeMdxFrames]);
    let rawOut: OrtTensorLike | undefined;
    try {
      const outputs = await session.run({ [inputName]: inputTensor });
      rawOut = outputs[outputName];
      if (!rawOut) {
        throw new Error('MDX ONNX separation model returned an empty output map.');
      }
      return rawOut.data instanceof Float32Array ? rawOut.data.slice() : Float32Array.from(rawOut.data);
    } finally {
      inputTensor.dispose?.();
      rawOut?.dispose?.();
    }
  };
}

async function runMdxChunk(
  runModel: SpectrogramModel,
  chunk: AudioChunk,
  n: number,
  maxInFlight: number
): Promise<{ readonly vocalLeft: Float32Array; readonly vocalRight: Float32Array }> {
  const srcLeft = chunk.left.subarray(0, n);
  const srcRight = chunk.right.subarray(0, n);
  const stereo44k =
    chunk.sampleRate === MDX_SAMPLE_RATE
      ? { left: srcLeft, right: srcRight }
      : resampleStereo(srcLeft, srcRight, chunk.sampleRate, MDX_SAMPLE_RATE);

  const frames = activeMdxFrames;
  const voc44k = await runMdxSegmented(
    stereo44k.left,
    stereo44k.right,
    async (segLeft, segRight) =>
      mdxStftInverse(await runModel(mdxStftForward(segLeft, segRight, true, frames)), frames),
    MDX_DEFAULT_OVERLAP,
    MDX_COMPENSATE,
    mdxWindowSamples(frames),
    maxInFlight
  );

  if (chunk.sampleRate === MDX_SAMPLE_RATE && voc44k.left.length === n) {
    return { vocalLeft: voc44k.left, vocalRight: voc44k.right };
  }
  const back = resampleStereo(voc44k.left, voc44k.right, MDX_SAMPLE_RATE, chunk.sampleRate, n);
  return { vocalLeft: back.left, vocalRight: back.right };
}

async function runRoformerChunk(
  session: OrtSessionLike,
  TensorCtor: new (type: 'float32', data: Float32Array, dims: readonly number[]) => OrtTensorLike,
  chunk: AudioChunk,
  n: number,
  inputName: string,
  firstOutputName: string
): Promise<{ readonly vocalLeft: Float32Array; readonly vocalRight: Float32Array }> {
  const srcLeft = chunk.left.subarray(0, n);
  const srcRight = chunk.right.subarray(0, n);
  const stereo44k =
    chunk.sampleRate === ROFORMER_SAMPLE_RATE
      ? { left: srcLeft, right: srcRight }
      : resampleStereo(srcLeft, srcRight, chunk.sampleRate, ROFORMER_SAMPLE_RATE);

  const voc44k = await runRoformerSegmented(
    stereo44k.left,
    stereo44k.right,
    async (segLeft, segRight) => {
      const stftIn = roformerStftForward(segLeft, segRight);
      const inputTensor = new TensorCtor('float32', stftIn, [1, ROFORMER_DIM_T, ROFORMER_FEATURES]);
      let rawOut: OrtTensorLike | undefined;
      try {
        const outputs = await session.run({ [inputName]: inputTensor });
        rawOut = outputs[firstOutputName];
        if (!rawOut) {
          throw new Error('BS-RoFormer ONNX separation model returned an empty output map.');
        }
        const maskFloat =
          rawOut.data instanceof Float32Array ? rawOut.data : Float32Array.from(rawOut.data);
        return roformerApplyComplexMaskAndIstft(stftIn, maskFloat);
      } finally {
        inputTensor.dispose?.();
        rawOut?.dispose?.();
      }
    },
    ROFORMER_DEFAULT_OVERLAP
  );

  if (chunk.sampleRate === ROFORMER_SAMPLE_RATE && voc44k.left.length === n) {
    return { vocalLeft: voc44k.left, vocalRight: voc44k.right };
  }
  const back = resampleStereo(voc44k.left, voc44k.right, ROFORMER_SAMPLE_RATE, chunk.sampleRate, n);
  return { vocalLeft: back.left, vocalRight: back.right };
}

/**
 * Separate a chunk, recovering if the GPU fails. Some browsers create a WebGPU session without
 * complaint and only fail when it first runs, and phones take the GPU away from pages that were in
 * the background. Our own engine gets one restart; after that the CPU takes over.
 */
async function runOnnxChunkWithFallback(requestId: number, chunk: AudioChunk): Promise<SeparatedChunk> {
  try {
    return await runOnnxChunk(chunk);
  } catch (error) {
    if (activeProvider !== 'webgpu' || !activeModelUrl) {
      throw error;
    }
  }

  const frames = activeMdxFrames;
  const arch = activeOnnxArch;
  const wasBuiltin = gpuModel !== null;
  const modelBytes = await loadModelBytesWithCacheAndMirrors(requestId, activeModelUrl);
  await releaseSession().catch(() => undefined);

  if (wasBuiltin) {
    try {
      await startGpuModel(modelBytes, frames);
      const result = await runOnnxChunk(chunk);
      freeBuffer(modelBytes);
      return result;
    } catch {
      await releaseSession();
    }
  }

  activeOnnxArch = arch;
  activeMdxFrames = frames === MDX_DIM_T ? frames : setMdxModelFrames(modelBytes, frames);
  const ort = await loadOrt(false);
  const session = await ort.InferenceSession.create(modelBytes, { executionProviders: ['wasm'] });
  freeBuffer(modelBytes);
  ortSession = session as unknown as OrtSessionLike;
  ortTensorCtor = ort.Tensor as unknown as typeof ortTensorCtor;
  activeProvider = 'wasm';
  return runOnnxChunk(chunk);
}

async function runOnnxChunk(chunk: AudioChunk): Promise<SeparatedChunk> {
  const startMs = performance.now();
  const n = Math.min(chunk.left.length, chunk.right.length);
  if (gpuModel) {
    const model = gpuModel;
    const vocals = await runMdxChunk((spectrogram) => model.run(spectrogram), chunk, n, 2);
    return toSeparatedChunk(chunk, n, vocals.vocalLeft, vocals.vocalRight, startMs);
  }
  if (!ortSession || !ortTensorCtor) {
    return runMidSideDsp(chunk, 'dsp-midside');
  }

  const inputName = ortSession.inputNames[0];
  const firstOutputName = ortSession.outputNames[0];
  if (!inputName || !firstOutputName) {
    throw new Error('Loaded ONNX separation model exposes missing input/output tensor names.');
  }

  let vocalLeft: Float32Array;
  let vocalRight: Float32Array;

  if (activeOnnxArch === 'mdx-4d') {
    const res = await runMdxChunk(
      ortSpectrogramModel(ortSession, ortTensorCtor, inputName, firstOutputName),
      chunk,
      n,
      1
    );
    vocalLeft = res.vocalLeft;
    vocalRight = res.vocalRight;
  } else if (activeOnnxArch === 'roformer-stft') {
    const res = await runRoformerChunk(ortSession, ortTensorCtor, chunk, n, inputName, firstOutputName);
    vocalLeft = res.vocalLeft;
    vocalRight = res.vocalRight;
  } else {
    const inputData = new Float32Array(2 * n);
    inputData.set(chunk.left.subarray(0, n), 0);
    inputData.set(chunk.right.subarray(0, n), n);

    const inputTensor = new ortTensorCtor('float32', inputData, [1, 2, n]);
    let rawOut: OrtTensorLike | undefined;
    try {
      const outputs = await ortSession.run({ [inputName]: inputTensor });
      rawOut = outputs[firstOutputName];
      if (!rawOut) {
        throw new Error('ONNX separation model returned an empty output map.');
      }
      const outFloat =
        rawOut.data instanceof Float32Array ? rawOut.data : Float32Array.from(rawOut.data);
      vocalLeft = outFloat.slice(0, n);
      vocalRight = outFloat.length >= 2 * n ? outFloat.slice(n, 2 * n) : vocalLeft.slice();
    } finally {
      inputTensor.dispose?.();
      rawOut?.dispose?.();
    }
  }

  return toSeparatedChunk(chunk, n, vocalLeft, vocalRight, startMs);
}

function toSeparatedChunk(
  chunk: AudioChunk,
  n: number,
  vocalLeft: Float32Array,
  vocalRight: Float32Array,
  startMs: number
): SeparatedChunk {
  // Derive instrumental by phase-coherent subtraction (`mix - vocals`).
  const instrumentalLeft = new Float32Array(n);
  const instrumentalRight = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    instrumentalLeft[i] = (chunk.left[i] ?? 0) - (vocalLeft[i] ?? 0);
    instrumentalRight[i] = (chunk.right[i] ?? 0) - (vocalRight[i] ?? 0);
  }

  const vocalMono16k = downsampleStereoTo16kMono(vocalLeft, vocalRight, chunk.sampleRate);
  return {
    index: chunk.index,
    startSec: chunk.startSec,
    durationSec: chunk.durationSec,
    sampleRate: chunk.sampleRate,
    instrumentalLeft,
    instrumentalRight,
    vocalLeft,
    vocalRight,
    vocalMono16k,
    modelId: activeModelId,
    provider: activeProvider,
    inferenceMs: performance.now() - startMs,
  };
}

workerScope.onmessage = (event: MessageEvent<SeparationWorkerRequest>) => {
  const msg = event.data;
  void (async () => {
    try {
      if (msg.type === 'init') {
        await handleInit(
          msg.requestId,
          msg.modelId,
          msg.modelUrl,
          msg.preferWebGpu,
          msg.mdxFrames ?? MDX_DIM_T,
          msg.gpuEngine ?? 'onnxruntime'
        );
      } else if (msg.type === 'separate') {
        const result = ortSession || gpuModel
          ? await runOnnxChunkWithFallback(msg.requestId, msg.chunk)
          : runMidSideDsp(msg.chunk, activeModelId);
        workerScope.postMessage(
          { type: 'separated', requestId: msg.requestId, result },
          [
            result.instrumentalLeft.buffer,
            result.instrumentalRight.buffer,
            result.vocalLeft.buffer,
            result.vocalRight.buffer,
            result.vocalMono16k.buffer,
          ]
        );
      } else if (msg.type === 'dispose') {
        await releaseSession();
        workerScope.postMessage({ type: 'disposed', requestId: msg.requestId });
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Unknown worker separation error.';
      workerScope.postMessage({ type: 'error', requestId: msg.requestId, message });
    }
  })();
};
