/**
 * Runs `SongImportController` end to end on a decoded file, with the built-in Mid/Side separator
 * standing in for the neural model (there are no Workers in this test environment).
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CachedSongData, SongOpfsCache } from '../audio';
import * as mediaFile from '../audio/mediaFile';
import { ChunkSeparator, separateMidSideChunk } from '../audio/separator';
import { FakeAudioBuffer, fakeStereo } from '../testing/fakeAudioBuffer';
import type { LyricsTrack, SongMetadata } from '../types/karaoke';
import { SongImportController, type ImportSnapshot, type SongImportCallbacks } from './importFlow';
import * as songLookup from './songLookup';

const SAMPLE_RATE = 44100;
const FRESH_LYRICS: LyricsTrack = {
  source: 'lrclib',
  isSynced: true,
  hasWordSync: false,
  offsetMs: 0,
  plainLyrics: 'Fresh line',
  lines: [{ start: 1, end: 4, text: 'Fresh line', words: [] }],
};

function lyricsTrack(text: string): LyricsTrack {
  return { ...FRESH_LYRICS, source: 'user-pasted', plainLyrics: text, lines: [{ start: 0.5, end: 3, text, words: [] }] };
}

function mockDecodedSong(durationSec: number, hasVideo = false): void {
  vi.spyOn(mediaFile, 'inspectMediaFile').mockResolvedValue({ hasVideo, durationSec });
  vi.spyOn(mediaFile, 'decodeSongFile').mockImplementation(async () =>
    fakeStereo(durationSec * SAMPLE_RATE, SAMPLE_RATE, (i) => 0.4 * Math.sin(i / 20), (i) => 0.2 * Math.sin(i / 20)),
  );
}

function setup(cacheOverrides: Partial<Record<keyof SongOpfsCache, unknown>> = {}) {
  const cache = {
    loadSong: vi.fn(async () => null),
    saveSong: vi.fn(async (input: { metadata: SongMetadata }) => ({ metadata: input.metadata })),
    saveVideo: vi.fn(async () => true),
    ...cacheOverrides,
  };
  const snapshots: ImportSnapshot[] = [];
  const callbacks = {
    onSnapshot: vi.fn((snap: ImportSnapshot) => void snapshots.push(snap)),
    onFileRead: vi.fn(),
    onMetadataAndLyrics: vi.fn(),
    onCachedSongLoaded: vi.fn(),
    onSongPrepared: vi.fn(),
    onSavedSongsChanged: vi.fn(),
    onNoteBarsUpdated: vi.fn(),
    onToast: vi.fn(),
  } satisfies SongImportCallbacks;
  const controller = new SongImportController(cache as unknown as SongOpfsCache, callbacks);
  return { controller, cache, callbacks, snapshots };
}

describe('SongImportController', () => {
  const song = new File([new Uint8Array([1, 2, 3])], 'Artist - Title.mp3', { type: 'audio/mpeg' });

  beforeEach(() => {
    vi.stubGlobal('AudioBuffer', FakeAudioBuffer);
    vi.spyOn(songLookup, 'resolveSongLyrics').mockImplementation(async (metadata) => ({
      metadata,
      lyrics: FRESH_LYRICS,
      lyricConfidence: 'high',
      lyricCandidates: [],
      incomplete: false,
    }));
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('prepares a whole song and saves it, with stems that add back up to the original', async () => {
    mockDecodedSong(25);
    const { controller, cache, callbacks, snapshots } = setup();
    await controller.startFromFile(song);

    expect(callbacks.onSongPrepared).toHaveBeenCalledTimes(1);
    const prepared = callbacks.onSongPrepared.mock.calls[0]?.[0];
    expect(prepared.metadata).toMatchObject({ title: 'Title', artist: 'Artist', durationSec: 25 });
    expect(prepared.metadata.fullDurationSec).toBeUndefined();
    expect(prepared.lyrics).toEqual(FRESH_LYRICS);

    const inst = prepared.buffers.instrumental.getChannelData(0);
    const voc = prepared.buffers.vocals.getChannelData(0);
    for (const i of [0, 100, 9 * SAMPLE_RATE, 12 * SAMPLE_RATE, 25 * SAMPLE_RATE - 1]) {
      expect(inst[i] + voc[i]).toBeCloseTo(0.4 * Math.sin(i / 20), 4);
    }

    expect(cache.saveSong).toHaveBeenCalledTimes(1);
    expect(cache.saveVideo).not.toHaveBeenCalled();
    const statuses = snapshots.map((s) => s.status);
    for (const status of ['reading-file', 'separating', 'syncing']) expect(statuses).toContain(status);
    expect(snapshots.at(-1)?.active).toBe(false);
  });

  it('hands over an uploaded video for the backdrop and saves it with the song', async () => {
    mockDecodedSong(3, true);
    const { controller, cache, callbacks } = setup();
    await controller.startFromFile(song);
    expect(callbacks.onFileRead.mock.calls[0]?.[1]).toBe(song);
    expect(cache.saveVideo).toHaveBeenCalledWith(expect.stringMatching(/^file-/), 'dsp-midside', song);
    await vi.waitFor(() => expect(callbacks.onSavedSongsChanged).toHaveBeenCalled());
  });

  it('replays a file that was already prepared, but redoes one that was stopped early', async () => {
    mockDecodedSong(3);
    const stem = fakeStereo(10, SAMPLE_RATE, () => 0);
    const cached = (fullDurationSec?: number): CachedSongData => ({
      entry: {
        cacheKey: 'k',
        metadata: { id: 'x', title: 'T', artist: 'A', durationSec: 1, ...(fullDurationSec ? { fullDurationSec } : {}) },
        modelId: 'dsp-midside',
        cachedAtMs: 0,
        totalBytes: 0,
        durationSec: 1,
        hasPitchBars: false,
        hasLyrics: true,
      },
      buffers: { instrumental: stem, vocals: stem },
      lyrics: FRESH_LYRICS,
    });

    const whole = setup({ loadSong: vi.fn(async () => cached()) });
    await whole.controller.startFromFile(song);
    expect(whole.callbacks.onCachedSongLoaded).toHaveBeenCalledTimes(1);
    expect(whole.callbacks.onSongPrepared).not.toHaveBeenCalled();

    const partial = setup({ loadSong: vi.fn(async () => cached(3)) });
    await partial.controller.startFromFile(song);
    expect(partial.callbacks.onCachedSongLoaded).not.toHaveBeenCalled();
    expect(partial.callbacks.onSongPrepared).toHaveBeenCalledTimes(1);
  });

  it('looks again for lyrics when a saved song has none', async () => {
    const stem = fakeStereo(10, SAMPLE_RATE, () => 0);
    const saved = (lyrics: LyricsTrack): CachedSongData => ({
      entry: {
        cacheKey: 'k', modelId: 'dsp-midside', cachedAtMs: 0, totalBytes: 0, durationSec: 1, hasPitchBars: false, hasLyrics: false,
        metadata: { id: 'x', title: 'T', artist: 'A', durationSec: 1 },
      },
      buffers: { instrumental: stem, vocals: stem },
      lyrics,
    });
    const nothingFound: LyricsTrack = { ...FRESH_LYRICS, source: 'none', isSynced: false, lines: [], plainLyrics: '' };
    for (const [lyrics, lookups] of [[nothingFound, 1], [FRESH_LYRICS, 0]] as const) {
      const { controller, callbacks } = setup({ loadSong: vi.fn(async () => saved(lyrics)) });
      await controller.loadFromCache('k');
      await new Promise((resolve) => setTimeout(resolve, 0));
      expect(callbacks.onMetadataAndLyrics).toHaveBeenCalledTimes(lookups);
    }
  });

  it('replaces saved lyrics that belong to another song', async () => {
    const stem = fakeStereo(10, SAMPLE_RATE, () => 0);
    const wrong: LyricsTrack = { ...FRESH_LYRICS, lrclibId: 7, matchedArtist: "Sound's Deli", matchedTitle: "Sound's Deli", plainLyrics: 'With caution' };
    const { controller, callbacks } = setup({
      loadSong: vi.fn(async (): Promise<CachedSongData> => ({
        entry: {
          cacheKey: 'k', modelId: 'dsp-midside', cachedAtMs: 0, totalBytes: 0, durationSec: 1, hasPitchBars: false, hasLyrics: true,
          metadata: { id: 'x', title: 'Deli', artist: 'Mor ve Ötesi', durationSec: 1 },
        },
        buffers: { instrumental: stem, vocals: stem },
        lyrics: wrong,
      })),
    });
    await controller.loadFromCache('k');
    await vi.waitFor(() => expect(callbacks.onMetadataAndLyrics).toHaveBeenCalledTimes(1));
    expect(callbacks.onMetadataAndLyrics.mock.calls[0]?.[1].plainLyrics).toBe('Fresh line');
    expect(callbacks.onToast).toHaveBeenCalledWith(expect.stringContaining('belonged to another song'), 'info');
  });

  it('never carries the previous song’s lyrics into the next one', async () => {
    mockDecodedSong(3);
    const { controller, callbacks } = setup();
    controller.setManualLyricsOverride(lyricsTrack('Old song'));
    controller.setPendingPlainLyrics('Old plain text');
    await controller.startFromFile(song);
    expect(callbacks.onMetadataAndLyrics.mock.calls[0]?.[1].plainLyrics).toBe('Fresh line');
    expect(callbacks.onSongPrepared.mock.calls[0]?.[0].lyrics.plainLyrics).toBe('Fresh line');
  });

  it('keeps lyrics the user supplied while the song was being prepared', async () => {
    mockDecodedSong(25);
    const { controller, callbacks } = setup();
    callbacks.onNoteBarsUpdated.mockImplementationOnce(() => controller.setManualLyricsOverride(lyricsTrack('Mine')));
    await controller.startFromFile(song);
    expect(callbacks.onSongPrepared.mock.calls[0]?.[0].lyrics.plainLyrics).toBe('Mine');
  });

  it('Stop & Sing Now keeps the finished part and remembers the full length', async () => {
    mockDecodedSong(60);
    const { controller, callbacks } = setup();
    callbacks.onNoteBarsUpdated.mockImplementationOnce(() => controller.finishEarly());
    await controller.startFromFile(song);
    const { metadata } = callbacks.onSongPrepared.mock.calls[0]?.[0];
    expect(metadata.durationSec).toBeGreaterThan(10);
    expect(metadata.durationSec).toBeLessThan(25);
    expect(metadata.fullDurationSec).toBe(60);
  });

  it('delivers nothing after being cancelled', async () => {
    mockDecodedSong(60);
    const { controller, cache, callbacks, snapshots } = setup();
    callbacks.onNoteBarsUpdated.mockImplementationOnce(() => controller.cancelImport());
    await controller.startFromFile(song);
    expect(callbacks.onSongPrepared).not.toHaveBeenCalled();
    expect(cache.saveSong).not.toHaveBeenCalled();
    expect(snapshots.at(-1)?.status).toBe('idle');
  });

  it('still lets you sing when the browser refuses to save', async () => {
    mockDecodedSong(3, true);
    const { controller, cache, callbacks } = setup({
      saveSong: vi.fn(async () => {
        throw new DOMException('full', 'QuotaExceededError');
      }),
    });
    await controller.startFromFile(song);
    expect(callbacks.onSongPrepared).toHaveBeenCalledTimes(1);
    expect(callbacks.onToast).toHaveBeenCalledWith(expect.stringContaining("Couldn't save"), 'warning');
    expect(cache.saveVideo).not.toHaveBeenCalled();
  });

  it('on an iPhone loads the model only while a song needs it', async () => {
    vi.stubGlobal('navigator', { userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 26_4 like Mac OS X) AppleWebKit/605.1.15 Version/26.4 Mobile/15E148 Safari/604.1', maxTouchPoints: 5 });
    mockDecodedSong(25);
    const init = vi.spyOn(ChunkSeparator.prototype, 'init');
    const isLoaded = (): boolean =>
      (init.mock.contexts.at(-1) as ChunkSeparator | undefined)?.getStatus().initialized ?? false;
    const { controller, cache, callbacks } = setup();

    await controller.preloadModel();
    expect(init).not.toHaveBeenCalled();

    let loadedWhileSaving: boolean | null = null;
    vi.mocked(cache.saveSong as (input: { metadata: SongMetadata }) => Promise<unknown>).mockImplementation(async (input: { metadata: SongMetadata }) => {
      loadedWhileSaving = isLoaded();
      return { metadata: input.metadata };
    });
    await controller.startFromFile(song);
    expect(callbacks.onSongPrepared).toHaveBeenCalledTimes(1);
    expect(init.mock.calls[0]?.[0]).toMatchObject({ mdxFrames: 64, gpuEngine: 'builtin' });
    expect(loadedWhileSaving).toBe(false);

    // Cancelling frees it too, and the next song loads it again.
    callbacks.onNoteBarsUpdated.mockImplementationOnce(() => controller.cancelImport());
    await controller.startFromFile(song);
    await vi.waitFor(() => expect(isLoaded()).toBe(false));
    await controller.startFromFile(song);
    expect(callbacks.onSongPrepared).toHaveBeenCalledTimes(2);

    // So does a failure partway through.
    vi.spyOn(ChunkSeparator.prototype, 'separate').mockRejectedValueOnce(new Error('out of memory'));
    await controller.startFromFile(song);
    expect(callbacks.onToast).toHaveBeenLastCalledWith('out of memory', 'error');
    await vi.waitFor(() => expect(isLoaded()).toBe(false));
  });

  it('says when vocals are being removed slowly, and why', async () => {
    mockDecodedSong(25);
    const useEngine = (status: { executionProvider: 'webgpu' | 'wasm'; note?: string }, chunkProviders: ('webgpu' | 'wasm')[]) => {
      const full = { initialized: true, activeModelId: 'mdx-voc-ft-webgpu' as const, isPreviewDsp: false, webgpuAvailable: true, ...status };
      vi.spyOn(ChunkSeparator.prototype, 'init').mockResolvedValue(full);
      vi.spyOn(ChunkSeparator.prototype, 'getStatus').mockReturnValue(full);
      let index = 0;
      vi.spyOn(ChunkSeparator.prototype, 'separate').mockImplementation(async (chunk) => ({
        ...separateMidSideChunk(chunk),
        provider: chunkProviders[index++] ?? chunkProviders.at(-1) ?? 'wasm',
      }));
    };
    const warnings = async (): Promise<string[]> => {
      const { controller, callbacks } = setup();
      await controller.startFromFile(song);
      expect(callbacks.onSongPrepared).toHaveBeenCalledTimes(1);
      return callbacks.onToast.mock.calls.filter(([, tone]) => tone === 'warning').map(([text]) => text);
    };

    useEngine({ executionProvider: 'webgpu' }, ['webgpu']);
    expect(await warnings()).toEqual([]);
    useEngine({ executionProvider: 'wasm' }, ['wasm']);
    expect(await warnings()).toEqual([expect.stringContaining('no GPU access')]);
    useEngine({ executionProvider: 'wasm', note: 'shader broke' }, ['wasm']);
    expect(await warnings()).toEqual([expect.stringContaining('(shader broke)')]);
    useEngine({ executionProvider: 'webgpu' }, ['webgpu', 'wasm']);
    expect(await warnings()).toEqual([expect.stringContaining('GPU stopped')]);
  });

  it('explains unreadable and overlong files instead of hanging', async () => {
    vi.spyOn(mediaFile, 'inspectMediaFile').mockResolvedValue({ hasVideo: false, durationSec: 3600 });
    const decode = vi.spyOn(mediaFile, 'decodeSongFile').mockRejectedValue(new Error("can't read"));
    const { controller, callbacks, snapshots } = setup();

    await controller.startFromFile(song);
    expect(callbacks.onToast).toHaveBeenLastCalledWith(expect.stringMatching(/60:00 long.*up to 20:00/), 'error');
    expect(decode).not.toHaveBeenCalled();

    vi.spyOn(mediaFile, 'inspectMediaFile').mockResolvedValue({ hasVideo: false });
    await controller.startFromFile(song);
    expect(callbacks.onToast).toHaveBeenLastCalledWith("can't read", 'error');
    expect(snapshots.at(-1)).toMatchObject({ active: true, status: 'error', errorMessage: "can't read" });
  });
});
