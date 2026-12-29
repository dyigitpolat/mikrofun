/** The separation worker must survive browsers whose WebGPU only fails once the model runs. */

import { beforeAll, describe, expect, it, vi } from 'vitest';
import { MDX_DIM_F, MDX_DIM_T } from './mdxStft';
import type { SeparationWorkerRequest, SeparationWorkerResponse } from './separation.worker';

const created: string[] = [];
const released: string[] = [];

vi.mock('onnxruntime-web', () => ({
  env: { wasm: { numThreads: 0 } },
  Tensor: class {
    constructor(
      readonly type: string,
      readonly data: Float32Array,
      readonly dims: readonly number[],
    ) {}
  },
  InferenceSession: {
    create: async (_bytes: Uint8Array, options: { executionProviders: string[] }) => {
      const provider = options.executionProviders[0] ?? '';
      created.push(provider);
      return {
        inputNames: ['input'],
        outputNames: ['output'],
        release: async () => void released.push(provider),
        run: async () => {
          if (provider === 'webgpu') throw new Error('device lost');
          return { output: { data: new Float32Array(4 * MDX_DIM_F * MDX_DIM_T), dims: [1, 4, MDX_DIM_F, MDX_DIM_T] } };
        },
      };
    },
  },
}));

const scope = globalThis as unknown as {
  onmessage: (event: { data: SeparationWorkerRequest }) => void;
  postMessage: (message: SeparationWorkerResponse) => void;
};

function request(message: SeparationWorkerRequest): Promise<SeparationWorkerResponse> {
  return new Promise((resolve) => {
    scope.postMessage = (response) => {
      if (response.type !== 'init-progress') resolve(response);
    };
    scope.onmessage({ data: message });
  });
}

describe('separation.worker.ts — WebGPU to WASM fallback', () => {
  beforeAll(async () => {
    vi.stubGlobal('fetch', async () => new Response(new Uint8Array([1, 2, 3])));
    await import('./separation.worker');
  });

  it('switches to WASM once and keeps separating when WebGPU fails at run time', async () => {
    const init = await request({
      type: 'init',
      requestId: 1,
      modelId: 'mdx-voc-ft-webgpu',
      modelUrl: 'https://example.test/model.onnx',
      preferWebGpu: true,
    });
    expect(init).toMatchObject({ type: 'init-ok', executionProvider: 'webgpu', isPreviewDsp: false });

    const samples = Float32Array.from({ length: 4410 }, (_, i) => Math.sin(i / 10));
    for (const requestId of [2, 3]) {
      const out = await request({
        type: 'separate',
        requestId,
        chunk: { index: 0, startSec: 0, durationSec: 0.1, sampleRate: 44100, left: samples, right: samples },
      });
      expect(out).toMatchObject({ type: 'separated', requestId });
    }
    expect(created).toEqual(['webgpu', 'wasm']);
    expect(released).toEqual(['webgpu']);
  });
});
