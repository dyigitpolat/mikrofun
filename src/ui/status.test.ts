/**
 * Unit tests for MikroFun's 5-step import status HUD
 * (`1. AI Model -> 2. Lyrics -> 3. Read File -> 4. Separate -> 5. Sync`),
 * always-visible Live Status Pill (with spinning & Ready to Sing states),
 * jargon-free consumer labels, circular accuracy/pitch cues, and Apple Music Sing
 * 60 fps word fill math.
 */

import { describe, expect, it } from 'vitest';
import type {
  FrameScoreResult,
  LyricLine,
  LyricsTrack,
  LyricWord,
  ModelLoadProgress,
  SessionScoreState,
} from '../types/karaoke';
import { repairOvershiftedLyricsTrack } from './appController';
import {
  classifyLineVisualState,
  computeWordFillPercent,
  resolveLyricsWindowState,
} from './lyricsOverlay';
import { shouldConnectTrailPoints } from './pitchCanvasDraw';
import { buildStageScrimBackground } from './stageTemplate';
import { formatSignedSecText } from './stageView';
import {
  computeSessionAccuracyPercent,
  deriveImportHudViewModel,
  deriveLiveStatusPill,
  derivePitchCue,
  formatModelLoadStats,
  resolveImportStageStep,
  type ImportStatusViewInput,
} from './statusFormatter';

function makeSnapshot(overrides: Partial<ImportStatusViewInput> = {}): ImportStatusViewInput {
  return {
    active: true,
    status: 'separating',
    message: '',
    separatedSec: 0,
    modelId: 'mdx-voc-ft-webgpu',
    isPreviewDsp: false,
    ...overrides,
  };
}

describe('Model loading progress display (downloading, compiling, ready)', () => {
  it('formats known-size download MB, percent, and consumer model badge cleanly', () => {
    const progress: ModelLoadProgress = {
      phase: 'downloading',
      loadedBytes: Math.round(24.3 * 1024 * 1024),
      totalBytes: Math.round(63.7 * 1024 * 1024),
      percent: 38,
      executionProvider: 'webgpu',
      message: 'Downloading vocal-removal model… 24.3 / 63.7 MB (38%)',
    };

    expect(formatModelLoadStats(progress)).toBe('Downloaded 24.3 / 63.7 MB (38%) · WebGPU');

    const hud = deriveImportHudViewModel(
      makeSnapshot({
        status: 'loading-model',
        stageStep: 1,
        modelProgress: progress,
      }),
    );
    expect(hud.visible).toBe(true);
    expect(hud.spinning).toBe(true);
    expect(hud.progressPercent).toBe(38);
    expect(hud.indeterminate).toBe(false);
    expect(hud.canStopAndSing).toBe(false);
    expect(hud.steps[0]?.label).toBe('1. AI Model');
    expect(hud.steps[0]?.state).toBe('active');
    expect(hud.steps[1]?.label).toBe('2. Lyrics');
    expect(hud.steps[1]?.state).toBe('pending');

    // Stop & Sing Now needs an import that has already separated something
    expect(deriveImportHudViewModel(makeSnapshot({ active: false, separatedSec: 20 })).canStopAndSing).toBe(false);
    expect(deriveImportHudViewModel(makeSnapshot({ separatedSec: 0 })).canStopAndSing).toBe(false);
    expect(deriveImportHudViewModel(makeSnapshot({ separatedSec: 6.0 })).canStopAndSing).toBe(true);
    expect(
      deriveImportHudViewModel(makeSnapshot({ status: 'syncing', separatedSec: 60 })).canStopAndSing,
    ).toBe(false);
  });

  it('uses indeterminate shimmer when totalBytes is unknown or while compiling WebGPU', () => {
    const unknownSize: ModelLoadProgress = {
      phase: 'downloading',
      loadedBytes: Math.round(12.5 * 1024 * 1024),
      message: 'Downloading vocal-removal model… 12.5 MB',
    };
    const dlHud = deriveImportHudViewModel(
      makeSnapshot({ status: 'loading-model', modelProgress: unknownSize }),
    );
    expect(dlHud.indeterminate).toBe(true);
    expect(dlHud.spinning).toBe(true);
    expect(dlHud.statsText).toBe('Downloaded 12.5 MB');

    const compiling: ModelLoadProgress = {
      phase: 'compiling',
      loadedBytes: Math.round(63.7 * 1024 * 1024),
      totalBytes: Math.round(63.7 * 1024 * 1024),
      percent: 100,
      executionProvider: 'webgpu',
      message: 'Compiling WebGPU shaders…',
    };
    const compileHud = deriveImportHudViewModel(
      makeSnapshot({ status: 'loading-model', modelProgress: compiling }),
    );
    expect(compileHud.indeterminate).toBe(true);
    expect(compileHud.progressPercent).toBe(100);
    expect(compileHud.statsText).toBe('Compiling model session · WebGPU');
  });
});

describe('5-step pipeline order (1. AI Model -> 2. Lyrics -> 3. Read File -> 4. Separate -> 5. Sync)', () => {
  it('resolves the active step from the import status', () => {
    expect(resolveImportStageStep('loading-model')).toBe(1);
    expect(resolveImportStageStep('reading-file')).toBe(3);
    expect(resolveImportStageStep('separating')).toBe(4);
    expect(resolveImportStageStep('syncing')).toBe(5);
    expect(resolveImportStageStep('error', 3)).toBe(3);
  });

  it('marks 1. AI Model done when preloaded while the file is read and lyrics are looked up', () => {
    const hud = deriveImportHudViewModel(
      makeSnapshot({ status: 'reading-file', modelReady: true, lyricsReady: false, fileReady: false }),
    );
    expect(hud.steps.map((s) => `${s.label}:${s.state}`)).toEqual([
      '1. AI Model:done',
      '2. Lyrics:active',
      '3. Read File:active',
      '4. Separate:pending',
      '5. Sync:pending',
    ]);
    expect(hud.indeterminate).toBe(true);
    expect(hud.statsText).toBe('Your file stays on this device');
  });

  it('keeps 3. Read File done when waiting on the model after the file was decoded', () => {
    const hud = deriveImportHudViewModel(
      makeSnapshot({ status: 'loading-model', modelReady: false, lyricsReady: true, fileReady: true }),
    );
    expect(hud.steps.map((s) => s.state)).toEqual(['active', 'done', 'done', 'pending', 'pending']);
  });

  it('shows separation progress, then syncing, then a retry hint on errors', () => {
    const separating = deriveImportHudViewModel(
      makeSnapshot({ separatedSec: 112.5, totalDurationSec: 265, modelReady: true, lyricsReady: true, fileReady: true }),
    );
    expect(separating.stageStep).toBe(4);
    expect(separating.message).toBe('Removing vocals · 1:52 / 4:25');
    const onEngine = (provider: 'webgpu' | 'wasm') =>
      deriveImportHudViewModel(makeSnapshot({ separatedSec: 5, totalDurationSec: 60, provider })).message;
    expect(onEngine('webgpu')).toBe('Removing vocals on GPU · 0:05 / 1:00');
    expect(onEngine('wasm')).toBe('Removing vocals on CPU · 0:05 / 1:00');
    expect(separating.progressPercent).toBe(42);
    expect(separating.indeterminate).toBe(false);
    expect(separating.statsText).toBe('42% done · Your file stays on this device');
    const statsWithEta = (remainingSec: number) =>
      deriveImportHudViewModel(makeSnapshot({ separatedSec: 10, totalDurationSec: 100, remainingSec })).statsText;
    expect(statsWithEta(12)).toBe('10% done · under a minute left · Your file stays on this device');
    expect(statsWithEta(55)).toContain('about 1 min left');
    expect(statsWithEta(560)).toContain('about 9 min left');

    const syncing = deriveImportHudViewModel(
      makeSnapshot({ status: 'syncing', separatedSec: 265, totalDurationSec: 265, modelReady: true, lyricsReady: true, fileReady: true }),
    );
    expect(syncing.steps.map((s) => s.state)).toEqual(['done', 'done', 'done', 'done', 'active']);

    const failed = deriveImportHudViewModel(makeSnapshot({ status: 'error', errorMessage: 'Nope.' }));
    expect(failed.message).toBe('Nope.');
    expect(failed.indicatorTone).toBe('rose');
    expect(failed.showStopAndSing).toBe(false);
  });
});

describe('Always-visible Live Status Pill states', () => {
  it('reflects background MDX AI & RoFormer AI preload cleanly', () => {
    const preloading = deriveLiveStatusPill({
      songImport: null,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      videoStatus: 'idle',
      backgroundModel: {
        progress: {
          phase: 'downloading',
          loadedBytes: Math.round(24.3 * 1024 * 1024),
          totalBytes: Math.round(63.7 * 1024 * 1024),
          percent: 38,
          executionProvider: 'webgpu',
          message: 'Downloading…',
        },
        ready: false,
        provider: 'webgpu',
        isPreviewDsp: false,
        modelId: 'mdx-voc-ft-webgpu',
      },
    });
    expect(preloading).toEqual({
      label: 'Downloading AI Model · 24.3 / 63.7 MB (38%)',
      tone: 'amber',
      pulse: true,
      spinning: true,
    });

    const readyMdx = deriveLiveStatusPill({
      songImport: null,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      videoStatus: 'idle',
      backgroundModel: {
        progress: null,
        ready: true,
        provider: 'webgpu',
        isPreviewDsp: false,
        modelId: 'mdx-voc-ft-webgpu',
      },
    });
    expect(readyMdx).toEqual({
      label: 'AI Ready',
      tone: 'emerald',
      pulse: false,
      spinning: false,
    });

    const readyRoformer = deriveLiveStatusPill({
      songImport: null,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      videoStatus: 'idle',
      backgroundModel: {
        progress: null,
        ready: true,
        provider: 'wasm',
        isPreviewDsp: false,
        modelId: 'roformer-webgpu',
      },
    });
    expect(readyRoformer).toEqual({
      label: 'RoFormer Ready',
      tone: 'emerald',
      pulse: false,
      spinning: false,
    });

    const readyFast = deriveLiveStatusPill({
      songImport: null,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      videoStatus: 'idle',
      backgroundModel: {
        progress: null,
        ready: true,
        provider: 'dsp',
        isPreviewDsp: true,
        modelId: 'dsp-midside',
      },
    });
    expect(readyFast).toEqual({
      label: 'Fast Mode',
      tone: 'emerald',
      pulse: false,
      spinning: false,
    });
  });

  it('reflects model loading, file reading, vocal removal, and errors with spinner flags', () => {
    expect(
      deriveLiveStatusPill({
        songImport: makeSnapshot({
          status: 'loading-model',
          modelProgress: { phase: 'downloading', loadedBytes: 100, percent: 38, message: '' },
        }),
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        videoStatus: 'idle',
      }),
    ).toEqual({ label: 'Loading AI Model · 38%', tone: 'amber', pulse: true, spinning: true });

    expect(
      deriveLiveStatusPill({
        songImport: makeSnapshot({
          status: 'loading-model',
          modelProgress: { phase: 'compiling', loadedBytes: 100, executionProvider: 'webgpu', message: '' },
        }),
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        videoStatus: 'idle',
      }),
    ).toEqual({ label: 'Compiling WebGPU…', tone: 'amber', pulse: true, spinning: true });

    const pillFor = (songImport: ImportStatusViewInput) =>
      deriveLiveStatusPill({
        songImport,
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        videoStatus: 'paused',
      });
    expect(pillFor(makeSnapshot({ status: 'reading-file' }))).toEqual({
      label: 'Reading File…',
      tone: 'violet',
      pulse: true,
      spinning: true,
    });
    expect(pillFor(makeSnapshot({ separatedSec: 24, totalDurationSec: 110 }))).toEqual({
      label: 'Removing Vocals · 0:24 / 1:50',
      tone: 'sky',
      pulse: true,
      spinning: true,
    });
    expect(pillFor(makeSnapshot({ status: 'error' }))).toEqual({
      label: 'Import Error',
      tone: 'rose',
      pulse: false,
      spinning: false,
    });
  });

  it('reflects Ready to Sing (paused loaded song) and video backdrop playback states', () => {
    expect(
      deriveLiveStatusPill({
        songImport: null,
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        hasLoadedTrack: true,
        videoStatus: 'paused',
      }),
    ).toEqual({ label: 'Ready to Sing', tone: 'emerald', pulse: false, spinning: false });

    expect(
      deriveLiveStatusPill({
        songImport: null,
        isPlaying: true,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        videoStatus: 'buffering',
      }),
    ).toEqual({ label: 'Video Buffering…', tone: 'amber', pulse: true, spinning: true });

    expect(
      deriveLiveStatusPill({
        songImport: null,
        isPlaying: true,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        videoStatus: 'playing',
      }),
    ).toEqual({ label: 'Video Playing', tone: 'emerald', pulse: true, spinning: false });

    expect(
      deriveLiveStatusPill({
        songImport: null,
        isPlaying: true,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        videoStatus: 'ambient-fallback',
      }),
    ).toEqual({ label: 'Playing · Ambient Stage', tone: 'violet', pulse: true, spinning: false });

    expect(
      deriveLiveStatusPill({
        songImport: null,
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        videoStatus: 'paused',
      }),
    ).toEqual({ label: 'Paused', tone: 'zinc', pulse: false, spinning: false });
  });
});

describe('Apple Music Sing 60 fps word fill, scrolling focus & pitch accuracy helpers', () => {
  it('interpolates progressive left-to-right word fill smoothly from 0% to 100%', () => {
    const word: LyricWord = { word: 'Adana', start: 1.0, end: 2.0 };
    expect(computeWordFillPercent(word, 0.5)).toBe(0);
    expect(computeWordFillPercent(word, 1.0)).toBe(0);
    expect(computeWordFillPercent(word, 1.38)).toBe(38);
    expect(computeWordFillPercent(word, 2.0)).toBe(100);
    expect(computeWordFillPercent(word, 2.8)).toBe(100);
  });

  it('detects >= 3.0s instrumental breaks and classifies visible multi-line slots', () => {
    const lines: readonly LyricLine[] = [
      { start: 4.5, end: 7.0, text: 'Line 1', words: [] },
      { start: 7.4, end: 10.0, text: 'Line 2', words: [] },
      { start: 14.5, end: 17.0, text: 'Line 3', words: [] },
    ];

    const intro = resolveLyricsWindowState(lines, 1.0);
    expect(intro.currentLineIndex).toBe(-1);
    expect(intro.nextLineIndex).toBe(0);
    expect(intro.breakCountdownSec).toBeCloseTo(3.5, 2);

    const active = resolveLyricsWindowState(lines, 8.0);
    expect(active.currentLineIndex).toBe(1);
    expect(active.focusLineIndex).toBe(1);
    expect(active.nextLineIndex).toBe(2);
    expect(active.breakCountdownSec).toBeNull();

    expect(classifyLineVisualState(0, 1, 1)).toBe('past');
    expect(classifyLineVisualState(1, 1, 1)).toBe('active');
    expect(classifyLineVisualState(2, 1, 1)).toBe('next');

    const interlude = resolveLyricsWindowState(lines, 11.5);
    expect(interlude.currentLineIndex).toBe(-1);
    expect(interlude.focusLineIndex).toBe(2);
    expect(interlude.breakCountdownSec).toBeCloseTo(3.0, 2);
  });

  it('computes circular accuracy ring percentage and inline pitch cues', () => {
    const score: SessionScoreState = {
      totalScore: 8600,
      pitchScore: 7000,
      phraseBonus: 800,
      prosodyBonus: 800,
      streak: 18,
      maxStreak: 22,
      counts: { perfect: 80, good: 15, ok: 5, miss: 0 },
      rank: 'A',
    };
    expect(computeSessionAccuracyPercent(score)).toBe(94);

    const flatFrame: FrameScoreResult = {
      activeNoteId: 1,
      grade: 'ok',
      accuracy: 0.45,
      semitoneError: -0.9,
      isRap: false,
    };
    expect(derivePitchCue(flatFrame)).toEqual({ label: 'Slightly Flat', tone: 'amber' });
    expect(derivePitchCue({ ...flatFrame, grade: 'perfect', semitoneError: 0.05 })).toEqual({
      label: 'On Pitch',
      tone: 'emerald',
    });
  });

  it('computes true-alpha stage scrim backgrounds converging to solid opaque rgb(7, 7, 11) at 100%', () => {
    expect(buildStageScrimBackground(1.0)).toBe('rgb(7, 7, 11)');
    expect(buildStageScrimBackground(0.9995)).toBe('rgb(7, 7, 11)');
    expect(buildStageScrimBackground(1.5)).toBe('rgb(7, 7, 11)');

    expect(buildStageScrimBackground(0.9)).toBe(
      'radial-gradient(ellipse at 50% 42%, rgba(7,7,11,0.900) 0%, rgba(7,7,11,0.935) 68%, rgba(6,6,10,0.965) 100%)',
    );
    expect(buildStageScrimBackground(0.4)).toBe(
      'radial-gradient(ellipse at 50% 42%, rgba(7,7,11,0.400) 0%, rgba(7,7,11,0.610) 68%, rgba(6,6,10,0.790) 100%)',
    );
    expect(buildStageScrimBackground(-0.2)).toBe(
      'radial-gradient(ellipse at 50% 42%, rgba(7,7,11,0.000) 0%, rgba(7,7,11,0.350) 68%, rgba(6,6,10,0.650) 100%)',
    );
  });

  it('prevents vertical pill/slash trail artifacts via shouldConnectTrailPoints', () => {
    const base = { timeSec: 10.0, displayMidi: 60, grade: 'perfect' as const, createdAtMs: 1000 };
    // Smooth singing frame (16 ms later, +0.4 semitone) -> connect
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.016, displayMidi: 60.4, grade: 'perfect', createdAtMs: 1016 }),
    ).toBe(true);
    // Boundary: 6-semitone leap within 0.14 s -> connect
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.14, displayMidi: 66, grade: 'good', createdAtMs: 1140 }),
    ).toBe(true);
    // Frozen / duplicate timestamp (dt === 0 or dt <= 0.004) -> reject (prevents vertical pill!)
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.0, displayMidi: 62, grade: 'inactive', createdAtMs: 1016 }),
    ).toBe(false);
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.003, displayMidi: 61, grade: 'perfect', createdAtMs: 1003 }),
    ).toBe(false);
    // Backward / negative dt -> reject
    expect(
      shouldConnectTrailPoints(base, { timeSec: 9.95, displayMidi: 60, grade: 'perfect', createdAtMs: 1016 }),
    ).toBe(false);
    // Gap > 0.14 s -> reject
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.2, displayMidi: 60, grade: 'perfect', createdAtMs: 1200 }),
    ).toBe(false);
    // Sudden octave / noise pitch spike (> 6 semitones) -> reject (prevents vertical slash!)
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.02, displayMidi: 67.2, grade: 'miss', createdAtMs: 1020 }),
    ).toBe(false);
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.02, displayMidi: 52.0, grade: 'inactive', createdAtMs: 1020 }),
    ).toBe(false);
  });

  it('auto-repairs already-saved lyrics overshifted past track duration while keeping valid shifts intact', () => {
    // Stale Adana Merkez saved track: +15992 ms offset pushed last line to 124.68 s on a 110.52 s track
    const overshifted: LyricsTrack = {
      source: 'lrclib',
      isSynced: true,
      hasWordSync: false,
      offsetMs: 15992,
      plainLyrics: '(Mesele çakal olmakta değil, yeğen)\nAdana merkez',
      lines: [
        { start: 16.732, end: 20.0, text: '(Mesele çakal olmakta değil, yeğen)', words: [] },
        { start: 120.0, end: 124.682, text: 'Adana merkez', words: [] },
      ],
    };
    const repaired = repairOvershiftedLyricsTrack(overshifted, 110.521);
    expect(repaired.offsetMs).toBe(0);
    expect(repaired.lines[0]?.start).toBeCloseTo(0.74, 2);
    expect(repaired.lines[1]?.end).toBeCloseTo(108.69, 2);

    // Legitimate +15 s MV intro shift that fits inside a 225 s video stays untouched
    const validMv: LyricsTrack = {
      ...overshifted,
      offsetMs: 15000,
      lines: [
        { start: 20.0, end: 25.0, text: 'Line 1', words: [] },
        { start: 215.0, end: 222.0, text: 'Line 2', words: [] },
      ],
    };
    expect(repairOvershiftedLyricsTrack(validMv, 225)).toBe(validMv);
  });

  it('formats signed millisecond lyric offsets into human-friendly seconds', () => {
    expect(formatSignedSecText(0)).toBe('0.0 s');
    expect(formatSignedSecText(-1500)).toBe('-1.5 s');
    expect(formatSignedSecText(2400)).toBe('+2.4 s');
    expect(formatSignedSecText(100)).toBe('+0.1 s');
    expect(formatSignedSecText(-100)).toBe('-0.1 s');
    expect(formatSignedSecText(Number.NaN)).toBe('0.0 s');
  });

  it('renders Step 5 AI Precision Sync cleanly inside unified 5-step import-hud with Stop & Sing hidden', () => {
    const step5Snap = makeSnapshot({
      active: true,
      status: 'syncing',
      modelReady: true,
      lyricsReady: true,
      fileReady: true,
      aiSyncProgress: {
        message: 'Aligning lyrics to vocals (42%)…',
        percent: 42,
        indeterminate: false,
      },
    });
    const hud = deriveImportHudViewModel(step5Snap);
    expect(hud.visible).toBe(true);
    expect(hud.stageStep).toBe(5);
    expect(hud.spinning).toBe(true);
    expect(hud.showStopAndSing).toBe(false);
    expect(hud.canStopAndSing).toBe(false);
    expect(hud.progressPercent).toBe(42);
    expect(hud.statsText).toBe('Step 5 of 5 · Word-by-word lyric alignment');
    expect(hud.steps.map((s) => `${s.label}:${s.state}`)).toEqual([
      '1. AI Model:done',
      '2. Lyrics:done',
      '3. Read File:done',
      '4. Separate:done',
      '5. Sync:active',
    ]);

    const pill = deriveLiveStatusPill({
      songImport: step5Snap,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      videoStatus: 'idle',
    });
    expect(pill.label).toBe('Syncing lyrics (42%)…');
    expect(pill.spinning).toBe(true);
  });
});
