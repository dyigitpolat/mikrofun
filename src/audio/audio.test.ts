import { describe, expect, it, vi } from 'vitest';

import type { AudioChunk, ModelLoadProgress, SeparatedChunk } from '../types/karaoke';
import {
  ChunkSeparator,
  DEFAULT_MDX_VOC_FT_URL,
  DEFAULT_MDX_VOC_FT_URLS,
  DEFAULT_ROFORMER_URL,
  MDX_CHUNK_SIZE,
  MDX_DIM_F,
  MDX_DIM_T,
  MDX_SAMPLE_RATE,
  MDX_SHORT_DIM_T,
  ROFORMER_CHUNK_SIZE,
  ROFORMER_DIM_T,
  ROFORMER_FEATURES,
  ROFORMER_MASK_ELEMENTS,
  ROFORMER_SAMPLE_RATE,
  SongOpfsCache,
  StemBuilder,
  YT_PLAYER_STATE,
  buildCacheKey,
  computeFileSongId,
  createCrossfadeWindow,
  detectDevice,
  downsampleStereoTo16kMono,
  mapYouTubePlayerState,
  mdxStftForward,
  mdxStftInverse,
  mdxWindowSamples,
  planSongChunks,
  resampleStereo,
  roformerApplyComplexMaskAndIstft,
  roformerStftForward,
  runMdxSegmented,
  separateMidSideChunk,
  shouldSeekVideoForDrift,
} from './index';
import { setMdxModelFrames } from './mdxModelPatch';
import { FakeAudioBuffer, fakeStereo } from '../testing/fakeAudioBuffer';
import type { SeparationWorkerRequest, SeparationWorkerResponse } from './index';

describe('youtube.ts — saved-song backdrop status and drift sync', () => {
  it('enforces the 150 ms drift-sync deadband cleanly', () => {
    expect(shouldSeekVideoForDrift(10.0, 10.0)).toBe(false);
    expect(shouldSeekVideoForDrift(10.0, 10.14)).toBe(false);
    expect(shouldSeekVideoForDrift(10.0, 9.86)).toBe(false);
    expect(shouldSeekVideoForDrift(10.0, 10.16)).toBe(true);
    expect(shouldSeekVideoForDrift(10.0, 9.5)).toBe(true);
    expect(shouldSeekVideoForDrift(Number.NaN, 10.0)).toBe(false);
  });

  it('maps raw YouTube IFrame API numeric state codes to typed VideoPlaybackStatus values', () => {
    expect(mapYouTubePlayerState(YT_PLAYER_STATE.UNSTARTED)).toBe('loading');
    expect(mapYouTubePlayerState(YT_PLAYER_STATE.ENDED)).toBe('ended');
    expect(mapYouTubePlayerState(YT_PLAYER_STATE.PLAYING)).toBe('playing');
    expect(mapYouTubePlayerState(YT_PLAYER_STATE.PAUSED)).toBe('paused');
    expect(mapYouTubePlayerState(YT_PLAYER_STATE.BUFFERING)).toBe('buffering');
    expect(mapYouTubePlayerState(YT_PLAYER_STATE.CUED)).toBe('loading');
    expect(mapYouTubePlayerState(-1)).toBe('loading');
    expect(mapYouTubePlayerState(5)).toBe('loading');
    expect(mapYouTubePlayerState(4)).toBe('idle');
    expect(mapYouTubePlayerState(99)).toBe('idle');
    expect(mapYouTubePlayerState(Number.NaN)).toBe('idle');
  });
});

/** A separated chunk holding a known vocal, half as loud on the right. */
function vocalChunk(start: number, end: number, sampleRate: number, vocal: (i: number) => number): SeparatedChunk {
  const left = Float32Array.from({ length: end - start }, (_, i) => vocal(start + i));
  const unused = new Float32Array(0);
  return {
    index: 0,
    startSec: start / sampleRate,
    durationSec: left.length / sampleRate,
    sampleRate,
    instrumentalLeft: unused,
    instrumentalRight: unused,
    vocalLeft: left,
    vocalRight: left.map((v) => v * 0.5),
    vocalMono16k: unused,
    modelId: 'dsp-midside',
    inferenceMs: 0,
  };
}

describe('overlapAdd.ts — COLA Hann stitching & 16 kHz mono downsampling', () => {
  it('creates a symmetric Hann crossfade window summing to exact unity (< 1e-6)', () => {
    const len = 4096;
    const overlap = 512;
    const w = createCrossfadeWindow(len, overlap, false, false);

    let maxErr = 0;
    for (let j = 0; j < overlap; j++) {
      const fadeIn = w[j] ?? 0;
      const fadeOut = w[len - overlap + j] ?? 0;
      maxErr = Math.max(maxErr, Math.abs(fadeIn + fadeOut - 1.0));
    }
    expect(maxErr).toBeLessThan(1e-6);
    expect(w[overlap]).toBe(1.0);
  });

  it('separates into stems that add back up to the song at every length, without fading its start or end', () => {
    vi.stubGlobal('AudioBuffer', FakeAudioBuffer);
    const sr = 1000;
    const windowSamples = 8 * sr;
    const overlapSamples = 1.5 * sr;
    const vocal = (i: number): number => 0.3 * Math.sin(i / 11);
    const backing = (i: number): number => 0.5 + 0.2 * Math.cos(i / 5);
    // Lengths on both sides of each boundary, where a short tail could break the crossfade.
    for (const total of [1, 400, windowSamples, windowSamples + 1, windowSamples + overlapSamples,
      windowSamples + overlapSamples + 1, 2 * windowSamples - overlapSamples, 21_000, 60_123]) {
      const song = fakeStereo(total, sr, (i) => vocal(i) + backing(i), (i) => 0.5 * vocal(i) + backing(i));
      const builder = new StemBuilder(song, 1.5);
      const spans = planSongChunks(total, windowSamples, overlapSamples);
      expect(spans.filter((span) => span.isLast)).toHaveLength(1);
      for (const span of spans) builder.addChunk(vocalChunk(span.start, span.end, sr, vocal), span.isLast);

      const { instrumental, vocals } = builder.finish();
      expect(vocals.length).toBe(total);
      expect(instrumental.length).toBe(total);
      let worst = 0;
      for (let i = 0; i < total; i++) {
        worst = Math.max(
          worst,
          Math.abs((vocals.getChannelData(0)[i] ?? 0) - vocal(i)),
          Math.abs((vocals.getChannelData(1)[i] ?? 0) - 0.5 * vocal(i)),
          Math.abs((instrumental.getChannelData(0)[i] ?? 0) - backing(i)),
          Math.abs((instrumental.getChannelData(1)[i] ?? 0) - backing(i)),
        );
      }
      expect(worst, `total=${total}`).toBeLessThan(1e-5);
    }
    expect(planSongChunks(0, windowSamples, overlapSamples)).toEqual([]);
    vi.unstubAllGlobals();
  });

  it('ends both stems with a fade when separation stops early, leaking no vocals into the backing', () => {
    vi.stubGlobal('AudioBuffer', FakeAudioBuffer);
    const sr = 1000;
    const vocal = (i: number): number => 0.3 * Math.sin(i / 11);
    const builder = new StemBuilder(fakeStereo(60 * sr, sr, (i) => vocal(i) + 0.5), 1.5);
    builder.addChunk(vocalChunk(0, 8 * sr, sr, vocal), false);
    builder.addChunk(vocalChunk(6.5 * sr, 14.5 * sr, sr, vocal), false);

    const { instrumental, vocals } = builder.finish();
    const backing = instrumental.getChannelData(0);
    expect(instrumental.length).toBe(14.5 * sr);
    expect(vocals.length).toBe(14.5 * sr);
    for (const i of [0, 7000, 12_000, 12_999]) expect(backing[i]).toBeCloseTo(0.5, 5);
    expect(backing[13_750]).toBeCloseTo(0.25, 2);
    expect(Math.abs(backing.at(-1) ?? 1)).toBeLessThan(1e-3);
    vi.unstubAllGlobals();
  });

  it('downsamples stereo 44.1 kHz / 48 kHz to exact 16 kHz mono length while preserving low-band tone', () => {
    const sr44 = 44100;
    const len44 = sr44 * 2;
    const l = new Float32Array(len44);
    const r = new Float32Array(len44);
    for (let i = 0; i < len44; i++) {
      const val = 0.5 * Math.sin((2 * Math.PI * 440 * i) / sr44);
      l[i] = val;
      r[i] = val;
    }

    const mono16 = downsampleStereoTo16kMono(l, r, sr44);
    expect(mono16.length).toBe(32000);

    // RMS of a 0.5-amplitude 440 Hz sine is ~0.3535; verify tone survives intact.
    let sq = 0;
    for (let i = 100; i < mono16.length - 100; i++) {
      const s = mono16[i] ?? 0;
      sq += s * s;
    }
    const rms = Math.sqrt(sq / (mono16.length - 200));
    expect(rms).toBeGreaterThan(0.32);
    expect(rms).toBeLessThan(0.38);

    const monoFrom48 = downsampleStereoTo16kMono(new Float32Array(48000), new Float32Array(48000), 48000);
    expect(monoFrom48.length).toBe(16000);
  });
});

describe('separator.ts — DSP chunk contract and worker protocol', () => {
  it('separates centered vocal from anti-phase stereo backing with exact reconstruction', async () => {
    const sr = 44100;
    const n = 4410; // 0.1 s
    const left = new Float32Array(n);
    const right = new Float32Array(n);
    const trueVoc = new Float32Array(n);
    const trueInst = new Float32Array(n);

    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const v = 0.4 * Math.sin(2 * Math.PI * 440 * t);
      const b = 0.3 * Math.sin(2 * Math.PI * 220 * t);
      trueVoc[i] = v;
      trueInst[i] = b;
      left[i] = v + b;
      right[i] = v - b;
    }

    const chunk: AudioChunk = {
      index: 0,
      startSec: 0,
      durationSec: 0.1,
      sampleRate: sr,
      left,
      right,
    };

    const separated = separateMidSideChunk(chunk);
    expect(separated.modelId).toBe('dsp-midside');
    expect(separated.vocalMono16k.length).toBe(1600);

    let maxReconErr = 0;
    let maxVocErr = 0;
    for (let i = 0; i < n; i++) {
      const reconL = (separated.instrumentalLeft[i] ?? 0) + (separated.vocalLeft[i] ?? 0);
      const reconR = (separated.instrumentalRight[i] ?? 0) + (separated.vocalRight[i] ?? 0);
      maxReconErr = Math.max(
        maxReconErr,
        Math.abs(reconL - (left[i] ?? 0)),
        Math.abs(reconR - (right[i] ?? 0))
      );
      maxVocErr = Math.max(maxVocErr, Math.abs((separated.vocalLeft[i] ?? 0) - (trueVoc[i] ?? 0)));
    }
    expect(maxReconErr).toBeLessThan(1e-6);
    expect(maxVocErr).toBeLessThan(1e-6);

    // Exercise ChunkSeparator lifecycle in non-Worker Node test environment
    const sep = new ChunkSeparator();
    const status = await sep.init({ modelId: 'dsp-midside' });
    expect(status.initialized).toBe(true);
    expect(status.isPreviewDsp).toBe(true);
    const out = await sep.separate(chunk);
    expect(out.index).toBe(0);
    await sep.dispose();
    expect(sep.getStatus().initialized).toBe(false);
  });

  it('emits uniform ready progress in inline DSP mode when onProgress is provided', async () => {
    const events: ModelLoadProgress[] = [];
    const sep = new ChunkSeparator();
    const status = await sep.init({
      modelId: 'dsp-midside',
      onProgress: (progress) => events.push(progress),
    });

    expect(status.initialized).toBe(true);
    expect(status.executionProvider).toBe('dsp');
    expect(events).toHaveLength(1);
    expect(events[0]?.phase).toBe('ready');
    expect(events[0]?.executionProvider).toBe('dsp');
    expect(events[0]?.percent).toBe(100);
    await sep.dispose();
  });

  it('routes worker init-progress updates to onProgress without resolving init() early', async () => {
    const globalWithWorker = globalThis as unknown as { Worker?: typeof Worker };
    const originalWorker = globalWithWorker.Worker;

    const plannedProgress: readonly ModelLoadProgress[] = [
      {
        phase: 'downloading',
        loadedBytes: 25_480_397,
        totalBytes: 66_794_291,
        percent: 38,
        message: 'Downloading vocal-removal model… 24.3 / 63.7 MB (38%)',
      },
      {
        phase: 'downloading',
        loadedBytes: 66_794_291,
        totalBytes: 66_794_291,
        percent: 100,
        message: 'Downloading vocal-removal model… 63.7 / 63.7 MB (100%)',
      },
      {
        phase: 'compiling',
        loadedBytes: 66_794_291,
        totalBytes: 66_794_291,
        percent: 100,
        executionProvider: 'webgpu',
        message: 'Compiling WebGPU vocal-removal model…',
      },
      {
        phase: 'ready',
        loadedBytes: 66_794_291,
        totalBytes: 66_794_291,
        percent: 100,
        executionProvider: 'webgpu',
        message: 'WebGPU vocal-removal model ready.',
      },
    ];

    let settledBeforeInitOk = false;

    class MockSeparationWorker {
      onmessage: ((event: MessageEvent<SeparationWorkerResponse>) => void) | null = null;
      onerror: ((event: ErrorEvent) => void) | null = null;

      postMessage(request: SeparationWorkerRequest): void {
        if (request.type === 'init') {
          queueMicrotask(() => {
            for (const progress of plannedProgress) {
              this.emit({
                type: 'init-progress',
                requestId: request.requestId,
                progress,
              });
            }
            if (!settledBeforeInitOk) {
              this.emit({
                type: 'init-ok',
                requestId: request.requestId,
                activeModelId: request.modelId,
                executionProvider: 'webgpu',
                isPreviewDsp: false,
              });
            }
          });
        } else if (request.type === 'dispose') {
          queueMicrotask(() => {
            this.emit({ type: 'disposed', requestId: request.requestId });
          });
        }
      }

      terminate(): void {
        // No-op in mock worker.
      }

      private emit(data: SeparationWorkerResponse): void {
        this.onmessage?.({ data } as MessageEvent<SeparationWorkerResponse>);
      }
    }

    globalWithWorker.Worker = MockSeparationWorker as unknown as typeof Worker;
    const sep = new ChunkSeparator();

    try {
      const received: ModelLoadProgress[] = [];
      let initResolved = false;

      const initPromise = sep
        .init({
          modelId: 'mdx-voc-ft-webgpu',
          modelUrl: 'https://example.invalid/UVR-MDX-NET-Voc_FT.onnx',
          onProgress: (progress) => {
            if (initResolved) {
              settledBeforeInitOk = true;
            }
            received.push(progress);
          },
        })
        .then((status) => {
          initResolved = true;
          return status;
        });

      const status = await initPromise;
      expect(settledBeforeInitOk).toBe(false);
      expect(received).toEqual(plannedProgress);
      expect(status.initialized).toBe(true);
      expect(status.activeModelId).toBe('mdx-voc-ft-webgpu');
      expect(status.executionProvider).toBe('webgpu');
      expect(status.isPreviewDsp).toBe(false);

      // Verify backwards compatibility when onProgress is omitted while worker emits init-progress
      const statusWithoutCb = await sep.init({
        modelId: 'mdx-voc-ft-webgpu',
        modelUrl: 'https://example.invalid/UVR-MDX-NET-Voc_FT.onnx',
      });
      expect(statusWithoutCb.initialized).toBe(true);
      expect(statusWithoutCb.executionProvider).toBe('webgpu');
    } finally {
      await sep.dispose();
      if (originalWorker === undefined) {
        delete globalWithWorker.Worker;
      } else {
        globalWithWorker.Worker = originalWorker;
      }
    }
  });
});

describe('running on phones — device detection and short model windows', () => {
  const ua = {
    iphone: 'Mozilla/5.0 (iPhone; CPU iPhone OS 26_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.4 Mobile/15E148 Safari/604.1',
    iphoneChrome: 'Mozilla/5.0 (iPhone; CPU iPhone OS 26_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/150.0 Mobile/15E148 Safari/604.1',
    macSafari: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.4 Safari/605.1.15',
    macChrome: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/150.0 Safari/537.36',
    android: 'Mozilla/5.0 (Linux; Android 16; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/150.0 Mobile Safari/537.36',
    firefox: 'Mozilla/5.0 (X11; Linux x86_64; rv:162.0) Gecko/20100101 Firefox/162.0',
  };
  it.each([
    ['iPhone Safari', ua.iphone, 5, true, 'builtin', 64],
    ['iPhone Chrome', ua.iphoneChrome, 5, true, 'builtin', 64],
    ['iPad posing as a Mac', ua.macSafari, 5, true, 'builtin', 64],
    ['Mac Safari', ua.macSafari, 0, false, 'builtin', 128],
    ['Mac Chrome', ua.macChrome, 0, false, 'onnxruntime', 256],
    ['Android Chrome', ua.android, 5, false, 'onnxruntime', 64],
    ['Firefox', ua.firefox, 0, false, 'onnxruntime', 256],
  ])('%s', (_name, userAgent, maxTouchPoints, isIos, gpuEngine, mdxFrames) => {
    expect(detectDevice({ userAgent, maxTouchPoints })).toEqual({ isIos, gpuEngine, mdxFrames });
  });

  it('rewrites only the declared window length, and leaves an unexpected model alone', () => {
    const dims = [0x0a, 0x03, 0x08, 0x80, 0x18, 0x0a, 0x03, 0x08, 0x80, 0x02];
    const model = new Uint8Array([7, 0x0a, ...dims, 1, 2, ...dims, 3]);
    const expected = model.slice();
    for (const at of [10, 22]) expected.set([0xc0, 0x00], at);
    expect(setMdxModelFrames(model, 64)).toBe(64);
    expect(model).toEqual(expected);

    const other = new Uint8Array([7, ...dims, 3]);
    const before = other.slice();
    expect(setMdxModelFrames(other, 64)).toBe(256);
    expect(other).toEqual(before);
  });

  it('gives the same result with two windows under way, finishing in any order', async () => {
    const samples = MDX_SAMPLE_RATE * 5;
    const left = Float32Array.from({ length: samples }, (_, i) => Math.sin(i / 50));
    const separate = async (maxInFlight: number) => {
      let running = 0;
      let mostRunning = 0;
      let count = 0;
      const out = await runMdxSegmented(left, left, async (l, r) => {
        const index = count++;
        mostRunning = Math.max(mostRunning, ++running);
        await new Promise((resolve) => setTimeout(resolve, index % 2 === 0 ? 8 : 1));
        running -= 1;
        return { left: l.map((v) => v * (1 + index)), right: r.slice() };
      }, 0.25, 1, mdxWindowSamples(MDX_SHORT_DIM_T), maxInFlight);
      return { out, mostRunning };
    };
    const one = await separate(1);
    const two = await separate(2);
    expect(one.mostRunning).toBe(1);
    expect(two.mostRunning).toBe(2);
    expect(two.out).toEqual(one.out);
  });

  it('gets the original audio back through 64-frame windows', async () => {
    const samples = MDX_SAMPLE_RATE * 4;
    // Above the three lowest bins, which the model always drops.
    const left = Float32Array.from({ length: samples }, (_, i) => 0.4 * Math.sin((2 * Math.PI * 440 * i) / MDX_SAMPLE_RATE));
    const right = Float32Array.from({ length: samples }, (_, i) => 0.3 * Math.sin((2 * Math.PI * 1200 * i) / MDX_SAMPLE_RATE));
    let windows = 0;
    const out = await runMdxSegmented(
      left,
      right,
      async (l, r) => {
        windows += 1;
        expect(l).toHaveLength(mdxWindowSamples(MDX_SHORT_DIM_T));
        return mdxStftInverse(mdxStftForward(l, r, true, MDX_SHORT_DIM_T), MDX_SHORT_DIM_T);
      },
      0.25,
      1,
      mdxWindowSamples(MDX_SHORT_DIM_T),
    );
    expect(windows).toBeGreaterThan(2);
    let worst = 0;
    for (let i = 4000; i < samples - 4000; i++) {
      worst = Math.max(worst, Math.abs((out.left[i] ?? 0) - (left[i] ?? 0)), Math.abs((out.right[i] ?? 0) - (right[i] ?? 0)));
    }
    expect(worst).toBeLessThan(1e-3);
  });
});

describe('mediaFile.ts — song IDs and separation windows', () => {
  it('derives the same ID from the same bytes and a different ID when any sampled part changes', async () => {
    const bytes = new Uint8Array(5 * 1024 * 1024).map((_, i) => (i * 31) % 251);
    const id = await computeFileSongId(new Blob([bytes]));
    expect(id).toMatch(/^file-[0-9a-f]{32}$/);
    expect(await computeFileSongId(new Blob([bytes]))).toBe(id);

    for (const offset of [0, Math.floor(bytes.length / 2), bytes.length - 1]) {
      const changed = bytes.slice();
      changed[offset] = (changed[offset] ?? 0) ^ 0xff;
      expect(await computeFileSongId(new Blob([changed]))).not.toBe(id);
    }
    expect(await computeFileSongId(new Blob([bytes, new Uint8Array(1)]))).not.toBe(id);
    expect(await computeFileSongId(new Blob([new Uint8Array(3)]))).toMatch(/^file-/);
  });
});

describe('opfsCache.ts — key sanitization and safe non-OPFS fallback', () => {
  it('sanitizes cache keys and degrades gracefully when OPFS is unavailable', async () => {
    expect(buildCacheKey('5qChxU4BHVE', 'mdx-voc-ft-webgpu')).toBe('5qChxU4BHVE__mdx-voc-ft-webgpu');
    const cache = new SongOpfsCache();
    expect(await cache.isAvailable()).toBe(false);
    expect(await cache.listCachedSongs()).toEqual([]);
    expect(await cache.hasSong('5qChxU4BHVE')).toBe(false);
    expect(await cache.loadSong('5qChxU4BHVE')).toBeNull();
  });
});

describe('mdxStft.ts — UVR-MDX-NET-Voc_FT N=7680 STFT/iSTFT, resampling & segmentation', () => {
  it('exposes verified HuggingFace CDN URLs for MDX-Voc-FT and BS-RoFormer', () => {
    expect(DEFAULT_MDX_VOC_FT_URLS.length).toBeGreaterThanOrEqual(3);
    expect(DEFAULT_MDX_VOC_FT_URL).toBe(DEFAULT_MDX_VOC_FT_URLS[0]);
    for (const url of DEFAULT_MDX_VOC_FT_URLS) {
      expect(url.startsWith('https://huggingface.co/')).toBe(true);
      expect(url.endsWith('UVR-MDX-NET-Voc_FT.onnx')).toBe(true);
    }
    expect(DEFAULT_ROFORMER_URL.startsWith('https://huggingface.co/')).toBe(true);
    expect(DEFAULT_ROFORMER_URL.endsWith('.onnx')).toBe(true);
  });

  it('reconstructs a 261,120-sample 440 Hz + 1200 Hz stereo signal with < 1e-4 error and zeroes bins 0..2', () => {
    const left = new Float32Array(MDX_CHUNK_SIZE);
    const right = new Float32Array(MDX_CHUNK_SIZE);
    // Smooth cosine edge taper avoids >17.64 kHz reflect-boundary discontinuities above dim_f=3072.
    const taperLen = 4096;
    for (let i = 0; i < MDX_CHUNK_SIZE; i++) {
      let env = 1;
      if (i < taperLen) {
        env = 0.5 * (1 - Math.cos((Math.PI * i) / taperLen));
      } else if (i >= MDX_CHUNK_SIZE - taperLen) {
        env = 0.5 * (1 - Math.cos((Math.PI * (MDX_CHUNK_SIZE - 1 - i)) / taperLen));
      }
      const t = i / MDX_SAMPLE_RATE;
      left[i] = env * (0.5 * Math.sin(2 * Math.PI * 440 * t) + 0.3 * Math.cos(2 * Math.PI * 1200 * t));
      right[i] = env * (0.4 * Math.sin(2 * Math.PI * 660 * t) - 0.25 * Math.cos(2 * Math.PI * 1800 * t));
    }

    const spec = mdxStftForward(left, right, true);
    expect(spec.length).toBe(4 * MDX_DIM_F * MDX_DIM_T);

    // Bins 0, 1, 2 must be strictly zeroed across all 4 channels and 256 frames.
    for (let c = 0; c < 4; c++) {
      for (let f = 0; f < 3; f++) {
        for (let t = 0; t < MDX_DIM_T; t++) {
          expect(spec[(c * MDX_DIM_F + f) * MDX_DIM_T + t]).toBe(0);
        }
      }
    }

    const rec = mdxStftInverse(spec);
    expect(rec.left.length).toBe(MDX_CHUNK_SIZE);
    expect(rec.right.length).toBe(MDX_CHUNK_SIZE);

    let maxErr = 0;
    for (let i = 0; i < MDX_CHUNK_SIZE; i++) {
      maxErr = Math.max(
        maxErr,
        Math.abs((rec.left[i] ?? 0) - (left[i] ?? 0)),
        Math.abs((rec.right[i] ?? 0) - (right[i] ?? 0))
      );
    }
    expect(maxErr).toBeLessThan(1e-4);
  });

  it('resamples 48 kHz <-> 44.1 kHz stereo cleanly and blends multi-window MDX segments', async () => {
    const sr48 = 48000;
    const n48 = 4800; // 0.1 s
    const inL = new Float32Array(n48);
    const inR = new Float32Array(n48);
    for (let i = 0; i < n48; i++) {
      const t = i / sr48;
      inL[i] = 0.5 * Math.sin(2 * Math.PI * 440 * t);
      inR[i] = 0.4 * Math.cos(2 * Math.PI * 880 * t);
    }

    const down = resampleStereo(inL, inR, sr48, MDX_SAMPLE_RATE);
    expect(down.left.length).toBe(4410);
    const back = resampleStereo(down.left, down.right, MDX_SAMPLE_RATE, sr48, n48);
    expect(back.left.length).toBe(n48);

    let maxResampleErr = 0;
    for (let i = 16; i < n48 - 16; i++) {
      maxResampleErr = Math.max(
        maxResampleErr,
        Math.abs((back.left[i] ?? 0) - (inL[i] ?? 0)),
        Math.abs((back.right[i] ?? 0) - (inR[i] ?? 0))
      );
    }
    expect(maxResampleErr).toBeLessThan(5e-3);

    // 8.0 s stereo chunk (352,800 samples) -> 2 overlapping MDX segments, identity pass-through.
    const len8s = MDX_SAMPLE_RATE * 8;
    const mixL = new Float32Array(len8s);
    const mixR = new Float32Array(len8s);
    for (let i = 0; i < len8s; i++) {
      mixL[i] = Math.sin((2 * Math.PI * 440 * i) / MDX_SAMPLE_RATE);
      mixR[i] = Math.cos((2 * Math.PI * 330 * i) / MDX_SAMPLE_RATE);
    }

    let segmentCalls = 0;
    const stitched = await runMdxSegmented(
      mixL,
      mixR,
      async (segL, segR) => {
        segmentCalls += 1;
        expect(segL.length).toBe(MDX_CHUNK_SIZE);
        expect(segR.length).toBe(MDX_CHUNK_SIZE);
        return { left: segL.slice(), right: segR.slice() };
      },
      0.25,
      1.0
    );

    expect(segmentCalls).toBe(2);
    expect(stitched.left.length).toBe(len8s);
    let maxSegErr = 0;
    for (let i = 0; i < len8s; i++) {
      maxSegErr = Math.max(
        maxSegErr,
        Math.abs((stitched.left[i] ?? 0) - (mixL[i] ?? 0)),
        Math.abs((stitched.right[i] ?? 0) - (mixR[i] ?? 0))
      );
    }
    expect(maxSegErr).toBeLessThan(1e-5);
  });
});

describe('roformerStft.ts — BS-RoFormer N=2048 STFT, complex-mask & iSTFT', () => {
  it('reconstructs a 352,800-sample stereo signal with unity complex mask (1 + 0i) within < 1e-4 error', () => {
    const left = new Float32Array(ROFORMER_CHUNK_SIZE);
    const right = new Float32Array(ROFORMER_CHUNK_SIZE);
    for (let i = 0; i < ROFORMER_CHUNK_SIZE; i++) {
      const t = i / ROFORMER_SAMPLE_RATE;
      left[i] = 0.5 * Math.sin(2 * Math.PI * 440 * t) + 0.3 * Math.cos(2 * Math.PI * 1200 * t);
      right[i] = 0.4 * Math.sin(2 * Math.PI * 660 * t) - 0.25 * Math.cos(2 * Math.PI * 1800 * t);
    }

    const stft = roformerStftForward(left, right);
    expect(stft.length).toBe(ROFORMER_DIM_T * ROFORMER_FEATURES);

    // Unity complex mask (1 + 0i) across all 2050 freq*stereo x 801 frames
    const unityMask = new Float32Array(ROFORMER_MASK_ELEMENTS);
    for (let i = 0; i < ROFORMER_MASK_ELEMENTS; i += 2) {
      unityMask[i] = 1.0;
    }

    const rec = roformerApplyComplexMaskAndIstft(stft, unityMask);
    expect(rec.left.length).toBe(ROFORMER_CHUNK_SIZE);
    expect(rec.right.length).toBe(ROFORMER_CHUNK_SIZE);

    let maxErr = 0;
    for (let i = 0; i < ROFORMER_CHUNK_SIZE; i++) {
      maxErr = Math.max(
        maxErr,
        Math.abs((rec.left[i] ?? 0) - (left[i] ?? 0)),
        Math.abs((rec.right[i] ?? 0) - (right[i] ?? 0))
      );
    }
    expect(maxErr).toBeLessThan(1e-4);

    // Half-gain mask (0.5 + 0i) scales reconstructed waveform by exact 0.5
    const halfMask = new Float32Array(ROFORMER_MASK_ELEMENTS);
    for (let i = 0; i < ROFORMER_MASK_ELEMENTS; i += 2) {
      halfMask[i] = 0.5;
    }
    const halfRec = roformerApplyComplexMaskAndIstft(stft, halfMask);
    let maxHalfErr = 0;
    for (let i = 0; i < ROFORMER_CHUNK_SIZE; i += 64) {
      maxHalfErr = Math.max(
        maxHalfErr,
        Math.abs((halfRec.left[i] ?? 0) - 0.5 * (left[i] ?? 0)),
        Math.abs((halfRec.right[i] ?? 0) - 0.5 * (right[i] ?? 0))
      );
    }
    expect(maxHalfErr).toBeLessThan(1e-4);
  });
});
