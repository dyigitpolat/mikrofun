/**
 * Main-thread facade for chunked in-browser vocal separation.
 *
 * Supports:
 *  - Neural WebGPU/WASM separation (`'mdx-voc-ft-webgpu'`, `'mdx-karaoke-webgpu'`, `'scnet-webgpu'`)
 *    inside `separation.worker.ts` when a user-configured or cached ONNX model URL is supplied.
 *  - Instant zero-download `'dsp-midside'` preview fallback (explicitly surfaced via
 *    `getStatus().isPreviewDsp === true` so the UI always labels preview DSP honestly).
 *
 * Lifecycle hygiene:
 * Calling `dispose()` requests `await session.release()` inside the worker and then
 * terminates the Worker thread so WebGPU/WASM allocations cannot leak across songs.
 */

import type {
  AudioChunk,
  ModelLoadProgress,
  SeparatedChunk,
  SeparationModelId,
} from '../types/karaoke';
import type { DeviceProfile } from './deviceProfile';
import { downsampleStereoTo16kMono } from './overlapAdd';
import type { SeparationWorkerRequest, SeparationWorkerResponse } from './separation.worker';

interface NavigatorWithGpu {
  readonly gpu?: {
    requestAdapter(): Promise<unknown | null>;
  };
}

/** Detect whether the current browser exposes a working WebGPU adapter. */
export async function isWebGpuAvailable(): Promise<boolean> {
  if (typeof navigator === 'undefined') {
    return false;
  }
  const nav = navigator as unknown as NavigatorWithGpu;
  if (!nav.gpu || typeof nav.gpu.requestAdapter !== 'function') {
    return false;
  }
  try {
    const adapter = await nav.gpu.requestAdapter();
    return adapter !== null;
  } catch {
    return false;
  }
}

/**
 * Pure Mid/Side stereo DSP separation helper (`mid = (L+R)/2`, `side = (L-R)/2`).
 * Guarantees exact additive reconstruction (`instrumental + vocals === mix`) and produces
 * the 16 kHz mono vocal buffer for downstream pitch/alignment pipelines.
 */
export function separateMidSideChunk(chunk: AudioChunk): SeparatedChunk {
  const startMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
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
  const endMs = typeof performance !== 'undefined' ? performance.now() : Date.now();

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
    modelId: 'dsp-midside',
    inferenceMs: Math.max(0, endMs - startMs),
  };
}

export interface SeparatorInitOptions {
  readonly modelId: SeparationModelId;
  /** Optional URL (HTTPS or Blob/OPFS URL) to an ONNX model for neural separation. */
  readonly modelUrl?: string;
  /** Prefer WebGPU over WASM when available (default: `true`). */
  readonly preferWebGpu?: boolean;
  /** MDX window length in STFT frames (default: 256). Shorter windows need less memory. */
  readonly mdxFrames?: number;
  /** Engine to use when WebGPU is available (default: ONNX Runtime). */
  readonly gpuEngine?: DeviceProfile['gpuEngine'];
  /** Optional progress callback invoked while downloading, compiling, or finalizing the model. */
  readonly onProgress?: (progress: ModelLoadProgress) => void;
}

export interface SeparatorStatus {
  readonly initialized: boolean;
  readonly activeModelId: SeparationModelId;
  readonly executionProvider: 'webgpu' | 'wasm' | 'dsp';
  /** True whenever the zero-download Mid/Side preview fallback is active instead of neural ONNX. */
  readonly isPreviewDsp: boolean;
  readonly webgpuAvailable: boolean;
  readonly note?: string;
}

interface PendingRequest {
  readonly resolve: (response: SeparationWorkerResponse) => void;
  readonly reject: (error: Error) => void;
  readonly onProgress?: (progress: ModelLoadProgress) => void;
}

/**
 * Managed worker facade for separating rolling `AudioChunk`s into stereo karaoke stems.
 */
export class ChunkSeparator {
  private worker: Worker | null = null;
  private nextRequestId = 1;
  private readonly pending = new Map<number, PendingRequest>();
  private status: SeparatorStatus = {
    initialized: false,
    activeModelId: 'dsp-midside',
    executionProvider: 'dsp',
    isPreviewDsp: true,
    webgpuAvailable: false,
  };

  getStatus(): SeparatorStatus {
    return this.status;
  }

  /**
   * Initialize the separation backend. Spawns `separation.worker.ts` in browser environments
   * and falls back cleanly to inline `dsp-midside` when `Worker` is unavailable (e.g. unit tests).
   */
  async init(options: SeparatorInitOptions): Promise<SeparatorStatus> {
    await this.dispose();
    const webgpuAvailable = await isWebGpuAvailable();
    const preferWebGpu = (options.preferWebGpu ?? true) && webgpuAvailable;

    if (typeof Worker === 'undefined') {
      if (options.modelId !== 'dsp-midside' && options.modelUrl) {
        throw new Error('Neural ONNX worker separation requires a browser Web Worker environment.');
      }
      options.onProgress?.({
        phase: 'ready',
        loadedBytes: 0,
        percent: 100,
        executionProvider: 'dsp',
        message: 'Mid/Side preview DSP ready.',
      });
      this.status = {
        initialized: true,
        activeModelId: 'dsp-midside',
        executionProvider: 'dsp',
        isPreviewDsp: true,
        webgpuAvailable: false,
        note: 'Preview-only Mid/Side DSP active (inline non-Worker environment).',
      };
      return this.status;
    }

    const worker = new Worker(new URL('./separation.worker.ts', import.meta.url), {
      type: 'module',
    });
    worker.onmessage = (event: MessageEvent<SeparationWorkerResponse>) => {
      this.handleWorkerResponse(event.data);
    };
    worker.onerror = (event: ErrorEvent) => {
      const err = new Error(event.message || 'Separation worker crashed.');
      this.rejectAllPending(err);
    };
    this.worker = worker;

    const response = await this.sendRequest(
      {
        type: 'init',
        requestId: this.allocateRequestId(),
        modelId: options.modelId,
        modelUrl: options.modelUrl,
        preferWebGpu,
        ...(options.mdxFrames !== undefined ? { mdxFrames: options.mdxFrames } : {}),
        ...(options.gpuEngine !== undefined ? { gpuEngine: options.gpuEngine } : {}),
      },
      undefined,
      options.onProgress
    );

    if (response.type !== 'init-ok') {
      throw new Error('Unexpected worker response during separator initialization.');
    }

    this.status = {
      initialized: true,
      activeModelId: response.activeModelId,
      executionProvider: response.executionProvider,
      isPreviewDsp: response.isPreviewDsp,
      webgpuAvailable,
      ...(response.note !== undefined ? { note: response.note } : {}),
    };
    return this.status;
  }

  /**
   * Separate one stereo `AudioChunk` into instrumental + isolated vocal + 16 kHz mono stems.
   */
  async separate(chunk: AudioChunk): Promise<SeparatedChunk> {
    if (!this.status.initialized) {
      await this.init({ modelId: 'dsp-midside' });
    }
    if (!this.worker) {
      return separateMidSideChunk(chunk);
    }

    // Clone buffers before transferring so callers retain safe access to the original chunk.
    const leftCopy = chunk.left.slice();
    const rightCopy = chunk.right.slice();
    const response = await this.sendRequest(
      {
        type: 'separate',
        requestId: this.allocateRequestId(),
        chunk: { ...chunk, left: leftCopy, right: rightCopy },
      },
      [leftCopy.buffer, rightCopy.buffer]
    );

    if (response.type !== 'separated') {
      throw new Error('Unexpected worker response during chunk separation.');
    }
    return response.result;
  }

  /**
   * Release any loaded ONNX session inside the worker and terminate the worker thread.
   */
  async dispose(): Promise<void> {
    const worker = this.worker;
    this.worker = null;
    if (worker) {
      try {
        await Promise.race([
          this.sendRequestOnWorker(worker, {
            type: 'dispose',
            requestId: this.allocateRequestId(),
          }),
          new Promise<void>((resolve) => {
            setTimeout(resolve, 1000);
          }),
        ]);
      } catch {
        // Always terminate the worker even if disposal timed out or errored.
      } finally {
        worker.terminate();
      }
    }
    this.rejectAllPending(new Error('ChunkSeparator disposed.'));
    this.status = {
      initialized: false,
      activeModelId: 'dsp-midside',
      executionProvider: 'dsp',
      isPreviewDsp: true,
      webgpuAvailable: this.status.webgpuAvailable,
    };
  }

  private allocateRequestId(): number {
    const id = this.nextRequestId;
    this.nextRequestId += 1;
    return id;
  }

  private sendRequest(
    request: SeparationWorkerRequest,
    transfer?: Transferable[],
    onProgress?: (progress: ModelLoadProgress) => void
  ): Promise<SeparationWorkerResponse> {
    if (!this.worker) {
      return Promise.reject(new Error('Separation worker is not running.'));
    }
    return this.sendRequestOnWorker(this.worker, request, transfer, onProgress);
  }

  private sendRequestOnWorker(
    worker: Worker,
    request: SeparationWorkerRequest,
    transfer?: Transferable[],
    onProgress?: (progress: ModelLoadProgress) => void
  ): Promise<SeparationWorkerResponse> {
    return new Promise<SeparationWorkerResponse>((resolve, reject) => {
      this.pending.set(request.requestId, {
        resolve,
        reject,
        ...(onProgress ? { onProgress } : {}),
      });
      worker.postMessage(request, transfer ?? []);
    });
  }

  private handleWorkerResponse(response: SeparationWorkerResponse): void {
    const entry = this.pending.get(response.requestId);
    if (!entry) {
      return;
    }
    if (response.type === 'init-progress') {
      entry.onProgress?.(response.progress);
      return;
    }
    this.pending.delete(response.requestId);
    if (response.type === 'error') {
      entry.reject(new Error(response.message));
      return;
    }
    entry.resolve(response);
  }

  private rejectAllPending(error: Error): void {
    for (const entry of this.pending.values()) {
      entry.reject(error);
    }
    this.pending.clear();
  }
}
