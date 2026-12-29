/** The separation worker must suit phones, and survive WebGPU that only fails once the model runs. */

import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { MDX_DIM_F, MDX_DIM_T } from './mdxStft';
import type { SeparationWorkerRequest, SeparationWorkerResponse } from './separation.worker';

const { created, released } = vi.hoisted(() => ({ created: [] as string[], released: [] as string[] }));

const inputDims: (readonly number[])[] = [];

function fakeOrt(build: 'webgpu build' | 'cpu build') {
  return {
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
      created.push(`${provider} on ${build}`);
      return {
        inputNames: ['input'],
        outputNames: ['output'],
        release: async () => void released.push(provider),
        run: async (feeds: Record<string, { dims: readonly number[] }>) => {
          if (provider === 'webgpu') throw new Error('device lost');
          const dims = feeds['input']?.dims ?? [];
          inputDims.push(dims);
          return { output: { data: new Float32Array(dims.reduce((a, b) => a * b, 1)), dims } };
        },
      };
    },
  },
  };
}

vi.mock('onnxruntime-web', () => fakeOrt('webgpu build'));
vi.mock('onnxruntime-web/wasm', () => fakeOrt('cpu build'));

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

describe('separation.worker.ts — runtime choice and fallback', () => {
  beforeAll(async () => {
    // Just enough of a model file: its input and output declarations.
    const dims = [0x0a, 0x03, 0x08, 0x80, 0x18, 0x0a, 0x03, 0x08, 0x80, 0x02];
    vi.stubGlobal('fetch', async () => new Response(new Uint8Array([9, ...dims, 9, ...dims, 9])));
    await import('./separation.worker');
  });

  beforeEach(() => {
    created.length = 0;
    released.length = 0;
    inputDims.length = 0;
  });

  it('runs short windows on the CPU-only build when asked, as phones do', async () => {
    await request({
      type: 'init',
      requestId: 1,
      modelId: 'mdx-voc-ft-webgpu',
      modelUrl: 'https://example.test/model.onnx',
      preferWebGpu: false,
      mdxFrames: 64,
    });
    const samples = new Float32Array(44100 * 3);
    const out = await request({
      type: 'separate',
      requestId: 2,
      chunk: { index: 0, startSec: 0, durationSec: 3, sampleRate: 44100, left: samples, right: samples },
    });
    expect(out.type).toBe('separated');
    if (out.type === 'separated') expect(out.result.vocalLeft).toHaveLength(samples.length);
    expect(created).toEqual(['wasm on cpu build']);
    expect(new Set(inputDims.map((d) => d.join()))).toEqual(new Set([`1,4,${MDX_DIM_F},64`]));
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
    expect(created).toEqual(['webgpu on webgpu build', 'wasm on cpu build']);
    expect(inputDims[0]).toEqual([1, 4, MDX_DIM_F, MDX_DIM_T]);
    expect(released).toEqual(['wasm', 'webgpu']);
  });
});
