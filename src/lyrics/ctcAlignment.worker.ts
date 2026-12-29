/**
 * Dedicated Web Worker for memory-safe chunked `mms_fa_uint8.onnx` CTC forced alignment.
 *
 * - Downloads `mms_fa_uint8.onnx` (~303 MB, Apache/CC-BY-NC-4.0) with streaming byte
 *   progress and persists it in Cache API (`mikrofun-models-v1`).
 * - Runs single-threaded ONNX Runtime Web WASM (`ort.env.wasm.numThreads = 1`, zero
 *   COOP/COEP headers required so YouTube IFrame & GitHub Pages work cleanly).
 * - Slices 16 kHz mono vocals into ~28 s chunks with 2.0 s overlap, trims 1.0 s from
 *   interior seams, and transfers packed `[numFrames, 28]` log-probabilities zero-copy
 *   back to the main thread for exact Viterbi CTC alignment.
 */

import {
  MMS_FA_EMISSION_VOCAB_SIZE,
  planAudioChunks,
  stitchChunkLogProbs,
  type CtcChunkEmission,
} from './ctcAligner';

export const CTC_MODEL_CACHE_NAME = 'mikrofun-models-v1';
export const DEFAULT_CTC_MODEL_URL =
  'https://huggingface.co/xycld/lyric-align-mms-fa/resolve/main/mms_fa_uint8.onnx';

const DOWNLOAD_PROGRESS_THROTTLE_MS = 100;
const CHUNK_SEC = 28.0;
const OVERLAP_SEC = 2.0;
const TARGET_SAMPLE_RATE = 16000;

/** Structured progress emitted during opt-in AI Precision Sync. */
export interface CtcAlignProgress {
  readonly phase: 'downloading' | 'compiling' | 'aligning' | 'ready';
  readonly loadedBytes?: number;
  readonly totalBytes?: number;
  readonly percent?: number;
  readonly message: string;
}

/** Messages sent from `ctcOnnxClient.ts` to this worker. */
export type CtcWorkerRequest =
  | {
      readonly type: 'align';
      readonly requestId: number;
      readonly modelUrl: string;
      readonly vocalMono16k: Float32Array;
      readonly sampleRate: number;
      readonly durationSec: number;
    }
  | {
      readonly type: 'abort';
      readonly requestId: number;
    }
  | {
      readonly type: 'dispose';
      readonly requestId: number;
    };

/** Messages posted back from this worker to `ctcOnnxClient.ts`. */
export type CtcWorkerResponse =
  | {
      readonly type: 'progress';
      readonly requestId: number;
      readonly progress: CtcAlignProgress;
    }
  | {
      readonly type: 'emissions';
      readonly requestId: number;
      readonly flatLogProbs: Float32Array;
      readonly numFrames: number;
      readonly vocabSize: number;
      readonly frameDurationSec: number;
    }
  | {
      readonly type: 'disposed';
      readonly requestId: number;
    }
  | {
      readonly type: 'error';
      readonly requestId: number;
      readonly message: string;
      readonly aborted?: boolean;
    };

interface MinimalWorkerScope {
  onmessage: ((event: MessageEvent<CtcWorkerRequest>) => void) | null;
  postMessage(message: CtcWorkerResponse, transfer?: Transferable[]): void;
}

interface OrtTensorLike {
  readonly data: Float32Array | ArrayLike<number>;
  readonly dims: readonly number[];
  dispose?(): void;
}

interface OrtSessionLike {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  run(feeds: Record<string, OrtTensorLike>): Promise<Record<string, OrtTensorLike>>;
  release(): Promise<void>;
}

const workerScope = globalThis as unknown as MinimalWorkerScope;

let ortSession: OrtSessionLike | null = null;
let loadedModelUrl: string | null = null;
let ortTensorCtor:
  | (new (type: 'float32', data: Float32Array, dims: readonly number[]) => OrtTensorLike)
  | null = null;

const abortedRequests = new Set<number>();
const activeFetchControllers = new Map<number, AbortController>();

function formatMegabytes(bytes: number): string {
  return (bytes / (1024 * 1024)).toFixed(1);
}

function postProgress(requestId: number, progress: CtcAlignProgress): void {
  workerScope.postMessage({
    type: 'progress',
    requestId,
    progress,
  });
}

function throwIfAborted(requestId: number): void {
  if (abortedRequests.has(requestId)) {
    throw new DOMException('AI Precision Sync cancelled.', 'AbortError');
  }
}

async function openModelCache(): Promise<Cache | null> {
  if (typeof caches === 'undefined') {
    return null;
  }
  try {
    return await caches.open(CTC_MODEL_CACHE_NAME);
  } catch {
    return null;
  }
}

async function loadCtcModelBytes(requestId: number, modelUrl: string): Promise<Uint8Array> {
  throwIfAborted(requestId);
  const cache = await openModelCache();

  if (cache) {
    try {
      const hit = await cache.match(modelUrl);
      if (hit && hit.ok) {
        const buffer = await hit.arrayBuffer();
        if (buffer.byteLength > 0) {
          postProgress(requestId, {
            phase: 'downloading',
            loadedBytes: buffer.byteLength,
            totalBytes: buffer.byteLength,
            percent: 100,
            message: `Loaded AI Precision Sync model from cache (${formatMegabytes(buffer.byteLength)} MB)`,
          });
          return new Uint8Array(buffer);
        }
      }
    } catch {
      // Fall through to network fetch on corrupt or blocked cache entry.
    }
  }

  const controller = new AbortController();
  activeFetchControllers.set(requestId, controller);
  try {
    const response = await fetch(modelUrl, { signal: controller.signal });
    if (!response.ok) {
      throw new Error(
        `Failed to download AI Precision Sync model from ${modelUrl} (HTTP ${response.status}).`,
      );
    }

    const contentLengthHeader = response.headers.get('content-length');
    const parsedTotal = contentLengthHeader ? Number.parseInt(contentLengthHeader, 10) : Number.NaN;
    const totalBytes = Number.isFinite(parsedTotal) && parsedTotal > 0 ? parsedTotal : undefined;

    postProgress(requestId, {
      phase: 'downloading',
      loadedBytes: 0,
      ...(totalBytes !== undefined ? { totalBytes, percent: 0 } : {}),
      message:
        totalBytes !== undefined
          ? `Downloading AI Precision Sync model… 0.0 / ${formatMegabytes(totalBytes)} MB (0%)`
          : 'Downloading AI Precision Sync model…',
    });

    let modelBytes: Uint8Array;
    if (!response.body) {
      const buffer = await response.arrayBuffer();
      modelBytes = new Uint8Array(buffer);
      const resolvedTotal = totalBytes ?? modelBytes.byteLength;
      postProgress(requestId, {
        phase: 'downloading',
        loadedBytes: modelBytes.byteLength,
        totalBytes: resolvedTotal,
        percent: 100,
        message: `Downloaded AI Precision Sync model (${formatMegabytes(modelBytes.byteLength)} MB)`,
      });
    } else {
      const reader = response.body.getReader();
      const chunks: Uint8Array[] = [];
      let loadedBytes = 0;
      let lastEmitMs = performance.now();
      let lastEmittedBytes = 0;

      for (;;) {
        throwIfAborted(requestId);
        const { done, value } = await reader.read();
        if (done) {
          break;
        }
        if (!value || value.byteLength === 0) {
          continue;
        }
        chunks.push(value);
        loadedBytes += value.byteLength;

        const now = performance.now();
        if (now - lastEmitMs >= DOWNLOAD_PROGRESS_THROTTLE_MS) {
          const percent =
            totalBytes !== undefined
              ? Math.min(100, Math.round((loadedBytes / totalBytes) * 100))
              : undefined;
          postProgress(requestId, {
            phase: 'downloading',
            loadedBytes,
            ...(totalBytes !== undefined ? { totalBytes } : {}),
            ...(percent !== undefined ? { percent } : {}),
            message:
              totalBytes !== undefined && percent !== undefined
                ? `Downloading AI Precision Sync model… ${formatMegabytes(loadedBytes)} / ${formatMegabytes(totalBytes)} MB (${percent}%)`
                : `Downloading AI Precision Sync model… ${formatMegabytes(loadedBytes)} MB`,
          });
          lastEmitMs = now;
          lastEmittedBytes = loadedBytes;
        }
      }

      if (loadedBytes > lastEmittedBytes) {
        const resolvedTotal = totalBytes ?? loadedBytes;
        const percent =
          resolvedTotal > 0 ? Math.min(100, Math.round((loadedBytes / resolvedTotal) * 100)) : 100;
        postProgress(requestId, {
          phase: 'downloading',
          loadedBytes,
          totalBytes: resolvedTotal,
          percent,
          message: `Downloaded AI Precision Sync model (${formatMegabytes(loadedBytes)} MB)`,
        });
      }

      modelBytes = new Uint8Array(loadedBytes);
      let offset = 0;
      for (const part of chunks) {
        modelBytes.set(part, offset);
        offset += part.byteLength;
      }
    }

    if (cache) {
      try {
        await cache.put(
          modelUrl,
          new Response(modelBytes.buffer as ArrayBuffer, {
            status: 200,
            headers: {
              'Content-Type': 'application/octet-stream',
              'Content-Length': String(modelBytes.byteLength),
            },
          }),
        );
      } catch {
        // Ignore Cache API quota errors (e.g. small incognito quota) and keep running from in-memory bytes.
      }
    }

    return modelBytes;
  } finally {
    activeFetchControllers.delete(requestId);
  }
}

async function releaseSession(): Promise<void> {
  if (!ortSession) {
    return;
  }
  try {
    await ortSession.release();
  } finally {
    ortSession = null;
    loadedModelUrl = null;
    ortTensorCtor = null;
  }
}

async function ensureSession(requestId: number, modelUrl: string): Promise<OrtSessionLike> {
  if (ortSession && loadedModelUrl === modelUrl && ortTensorCtor) {
    return ortSession;
  }
  await releaseSession();

  const modelBytes = await loadCtcModelBytes(requestId, modelUrl);
  throwIfAborted(requestId);

  postProgress(requestId, {
    phase: 'compiling',
    loadedBytes: modelBytes.byteLength,
    totalBytes: modelBytes.byteLength,
    percent: 100,
    message: 'Initializing AI Precision Sync WASM runtime…',
  });

  const ort = await import('onnxruntime-web/wasm');
  // Single-threaded WASM avoids SharedArrayBuffer / COOP-COEP requirements on GitHub Pages & YouTube embeds.
  ort.env.wasm.numThreads = 1;

  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['wasm'],
  });
  throwIfAborted(requestId);

  ortSession = session as unknown as OrtSessionLike;
  loadedModelUrl = modelUrl;
  ortTensorCtor = ort.Tensor as unknown as new (
    type: 'float32',
    data: Float32Array,
    dims: readonly number[],
  ) => OrtTensorLike;
  return ortSession;
}

function resampleLinearMono(
  samples: Float32Array,
  srcRate: number,
  dstRate: number,
): Float32Array {
  if (srcRate === dstRate || samples.length === 0) {
    return samples;
  }
  const outLen = Math.max(1, Math.round((samples.length * dstRate) / srcRate));
  const out = new Float32Array(outLen);
  const ratio = (samples.length - 1) / Math.max(1, outLen - 1);
  const lastIdx = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    if (idx >= lastIdx) {
      out[i] = samples[lastIdx] ?? 0;
    } else {
      out[i] = (samples[idx] ?? 0) * (1 - frac) + (samples[idx + 1] ?? 0) * frac;
    }
  }
  return out;
}

async function handleAlign(
  requestId: number,
  modelUrl: string,
  vocalMono: Float32Array,
  sampleRate: number,
  durationSec: number,
): Promise<void> {
  const mono16k =
    sampleRate === TARGET_SAMPLE_RATE
      ? vocalMono
      : resampleLinearMono(vocalMono, sampleRate, TARGET_SAMPLE_RATE);

  const totalDurationSec =
    Number.isFinite(durationSec) && durationSec > 0
      ? durationSec
      : mono16k.length / TARGET_SAMPLE_RATE;

  const session = await ensureSession(requestId, modelUrl);
  const TensorCtor = ortTensorCtor;
  if (!TensorCtor) {
    throw new Error('ONNX Runtime Tensor constructor unavailable.');
  }

  const inputName = session.inputNames[0] ?? 'waveform';
  const outputName = session.outputNames[0] ?? 'log_probs';
  const slices = planAudioChunks(mono16k.length, TARGET_SAMPLE_RATE, CHUNK_SEC, OVERLAP_SEC);
  const chunkEmissions: CtcChunkEmission[] = [];

  for (let i = 0; i < slices.length; i++) {
    throwIfAborted(requestId);
    const slice = slices[i];
    if (!slice) continue;

    const pct = Math.round((i / Math.max(1, slices.length)) * 100);
    postProgress(requestId, {
      phase: 'aligning',
      percent: pct,
      message: `Aligning vocals (${i + 1} / ${slices.length})…`,
    });

    const chunkAudio = mono16k.slice(slice.startSample, slice.endSample);
    const inputTensor = new TensorCtor('float32', chunkAudio, [1, chunkAudio.length]);
    let outputTensor: OrtTensorLike | undefined;
    try {
      const outputs = await session.run({ [inputName]: inputTensor });
      outputTensor = outputs[outputName] ?? Object.values(outputs)[0];
      if (!outputTensor) {
        throw new Error('MMS-FA ONNX model returned no output tensor.');
      }
      const dims = outputTensor.dims;
      const numFrames = dims.length >= 3 ? (dims[1] ?? 0) : (dims[0] ?? 0);
      const vocabSize = dims.length >= 3 ? (dims[2] ?? 29) : (dims[1] ?? 29);
      const rawData =
        outputTensor.data instanceof Float32Array
          ? new Float32Array(outputTensor.data)
          : Float32Array.from(outputTensor.data);

      chunkEmissions.push({
        data: rawData,
        numFrames,
        vocabSize,
        chunkDurationSec: chunkAudio.length / TARGET_SAMPLE_RATE,
        trimLeftSec: slice.trimLeftSec,
        trimRightSec: slice.trimRightSec,
      });
    } finally {
      inputTensor.dispose?.();
      outputTensor?.dispose?.();
    }
  }

  throwIfAborted(requestId);
  const { frames, frameDurationSec } = stitchChunkLogProbs(
    chunkEmissions,
    totalDurationSec,
    MMS_FA_EMISSION_VOCAB_SIZE,
  );

  const numFrames = frames.length;
  const vocabSize = MMS_FA_EMISSION_VOCAB_SIZE;
  const flatLogProbs = new Float32Array(numFrames * vocabSize);
  for (let f = 0; f < numFrames; f++) {
    const row = frames[f];
    if (row) {
      flatLogProbs.set(row, f * vocabSize);
    }
  }

  postProgress(requestId, {
    phase: 'aligning',
    percent: 100,
    message: 'Finalizing word-level timestamps…',
  });

  workerScope.postMessage(
    {
      type: 'emissions',
      requestId,
      flatLogProbs,
      numFrames,
      vocabSize,
      frameDurationSec,
    },
    [flatLogProbs.buffer],
  );
}

workerScope.onmessage = (event: MessageEvent<CtcWorkerRequest>): void => {
  const msg = event.data;

  if (msg.type === 'abort') {
    abortedRequests.add(msg.requestId);
    const controller = activeFetchControllers.get(msg.requestId);
    if (controller) {
      controller.abort();
      activeFetchControllers.delete(msg.requestId);
    }
    return;
  }

  if (msg.type === 'dispose') {
    void releaseSession()
      .then(() => {
        workerScope.postMessage({ type: 'disposed', requestId: msg.requestId });
      })
      .catch((err: unknown) => {
        workerScope.postMessage({
          type: 'error',
          requestId: msg.requestId,
          message: err instanceof Error ? err.message : String(err),
        });
      });
    return;
  }

  if (msg.type === 'align') {
    abortedRequests.delete(msg.requestId);
    void handleAlign(
      msg.requestId,
      msg.modelUrl,
      msg.vocalMono16k,
      msg.sampleRate,
      msg.durationSec,
    ).catch((err: unknown) => {
      const isAbort =
        abortedRequests.has(msg.requestId) ||
        (err instanceof DOMException && err.name === 'AbortError');
      workerScope.postMessage({
        type: 'error',
        requestId: msg.requestId,
        message: isAbort
          ? 'AI Precision Sync cancelled.'
          : err instanceof Error
            ? err.message
            : String(err),
        ...(isAbort ? { aborted: true } : {}),
      });
    });
  }
};
