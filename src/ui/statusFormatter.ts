/**
 * Pure status formatting and view-model derivation for MikroFun's 5-step import HUD,
 * always-visible Live Status Pill, circular Accuracy Ring, and inline Pitch Cue readout.
 *
 * Step order reflects true runtime execution:
 *   1. AI Model -> 2. Lyrics -> 3. Read File -> 4. Separate -> 5. Sync
 *
 * Kept strictly DOM-free so both runtime views (`stageView.ts`, `importFlow.ts`,
 * `appController.ts`) and Vitest unit tests share one canonical source of truth.
 */

import type {
  ImportStatus,
  FrameScoreResult,
  ModelLoadProgress,
  SeparationModelId,
  SessionScoreState,
  VideoPlaybackStatus,
} from '../types/karaoke';
import { formatTime } from './formatters';

/** Ordered 5-step pipeline stages displayed inside the import HUD. */
export type ImportStageStep = 1 | 2 | 3 | 4 | 5;

/** Visual state for each step badge inside the 5-step import HUD pipeline. */
export type PipelineStepState = 'pending' | 'active' | 'done';

/** Semantic visual tone shared by status pills, dots, spinners, pitch cues, and HUD badges. */
export type LiveStatusTone = 'amber' | 'emerald' | 'violet' | 'sky' | 'rose' | 'zinc';

/** Minimal snapshot fields needed by pure HUD and status pill formatters. */
export interface ImportStatusViewInput {
  readonly active: boolean;
  readonly status: ImportStatus;
  readonly message: string;
  readonly separatedSec: number;
  readonly modelId: SeparationModelId;
  readonly isPreviewDsp: boolean;
  readonly modelProgress?: ModelLoadProgress;
  readonly stageStep?: ImportStageStep;
  readonly modelReady?: boolean;
  readonly lyricsReady?: boolean;
  /** True once the uploaded file has been decoded. */
  readonly fileReady?: boolean;
  readonly totalDurationSec?: number;
  /** Estimated time until all vocals are removed, once at least one part is done. */
  readonly remainingSec?: number;
  /** What is running the vocal model. */
  readonly provider?: 'webgpu' | 'wasm' | 'dsp';
  readonly errorMessage?: string;
  /** Optional Step-5 word-by-word lyric alignment progress rendered inside the unified 5-step HUD. */
  readonly aiSyncProgress?: {
    readonly message: string;
    readonly percent: number;
    readonly indeterminate: boolean;
  } | null;
}

/** Optional parallel completion flags for the 5-step import HUD pipeline. */
export interface PipelineStepFlags {
  readonly modelReady?: boolean;
  readonly lyricsReady?: boolean;
  readonly isModelLoading?: boolean;
  readonly fileReady?: boolean;
}

/** Single step item rendered inside the 5-step import HUD indicator. */
export interface PipelineStepItem {
  readonly step: ImportStageStep;
  readonly label: string;
  readonly state: PipelineStepState;
}

/** Complete stateless view model for `[data-testid="import-hud"]`. */
export interface ImportHudViewModel {
  readonly visible: boolean;
  readonly stageStep: ImportStageStep;
  readonly steps: readonly PipelineStepItem[];
  readonly message: string;
  readonly statsText: string;
  readonly progressPercent: number;
  readonly indeterminate: boolean;
  readonly indicatorTone: LiveStatusTone;
  readonly indicatorPulse: boolean;
  readonly spinning: boolean;
  readonly showStopAndSing: boolean;
  readonly canStopAndSing: boolean;
}

/** Background model preload status surfaced quietly before any file is chosen. */
export interface BackgroundModelStatus {
  readonly progress: ModelLoadProgress | null;
  readonly ready: boolean;
  readonly provider: 'webgpu' | 'wasm' | 'dsp';
  readonly isPreviewDsp: boolean;
  readonly modelId?: SeparationModelId;
}

/** Inputs required to derive the always-visible `[data-testid="live-status-pill"]`. */
export interface LiveStatusPillInput {
  readonly songImport: ImportStatusViewInput | null;
  readonly isPlaying: boolean;
  readonly isLoadingTrack: boolean;
  readonly hasStartedPlayback: boolean;
  readonly hasLoadedTrack?: boolean;
  readonly videoStatus: VideoPlaybackStatus;
  readonly backgroundModel?: BackgroundModelStatus | null;
  readonly aiSyncLabel?: string | null;
}

/** Resolved display state for `[data-testid="live-status-pill"]`. */
export interface LiveStatusPillState {
  readonly label: string;
  readonly tone: LiveStatusTone;
  readonly pulse: boolean;
  readonly spinning: boolean;
}

/** Compact inline pitch cue displayed next to the Melody Ribbon. */
export interface PitchCueState {
  readonly label: string;
  readonly tone: LiveStatusTone;
}

const PIPELINE_STEP_LABELS: readonly { readonly step: ImportStageStep; readonly label: string }[] = [
  { step: 1, label: '1. AI Model' },
  { step: 2, label: '2. Lyrics' },
  { step: 3, label: '3. Read File' },
  { step: 4, label: '4. Separate' },
  { step: 5, label: '5. Sync' },
];

/** Format a byte count into megabytes with one decimal digit (`14.2`). */
export function formatMegabytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return '0.0';
  }
  return (bytes / (1024 * 1024)).toFixed(1);
}

/** Format a typed execution provider tag for user-facing HUD labels. */
export function formatExecutionProvider(provider: 'webgpu' | 'wasm' | 'dsp'): string {
  switch (provider) {
    case 'webgpu':
      return 'WebGPU';
    case 'wasm':
      return 'WASM';
    case 'dsp':
      return 'Fast Mode';
  }
}

/** Resolve which of the 5 pipeline stages is currently active for an import snapshot. */
export function resolveImportStageStep(
  status: ImportStatus,
  explicitStep?: ImportStageStep,
): ImportStageStep {
  if (explicitStep !== undefined) {
    return explicitStep;
  }
  switch (status) {
    case 'reading-file':
      return 3;
    case 'separating':
      return 4;
    case 'syncing':
      return 5;
    case 'loading-model':
    case 'idle':
    case 'error':
      return 1;
  }
}

/**
 * Compute `done` / `active` / `pending` states for all 5 pipeline steps:
 *   1. AI Model -> 2. Lyrics -> 3. Read File -> 4. Separate -> 5. Sync
 *
 * The model preloads in the background and lyrics resolve in parallel, so steps 1-3 follow their
 * own completion flags instead of the active step.
 */
export function buildPipelineSteps(
  activeStep: ImportStageStep,
  flags?: PipelineStepFlags,
): readonly PipelineStepItem[] {
  return PIPELINE_STEP_LABELS.map(({ step, label }) => {
    let state: PipelineStepState =
      step < activeStep ? 'done' : step === activeStep ? 'active' : 'pending';

    if (step === 1) {
      if (flags?.modelReady === true) {
        state = 'done';
      } else if (flags?.isModelLoading === true || flags?.modelReady === false) {
        state = 'active';
      }
    } else if (step === 2 && flags?.lyricsReady !== undefined) {
      state = flags.lyricsReady ? 'done' : 'active';
    } else if (step === 3 && flags?.fileReady === true) {
      state = 'done';
    }

    return { step, label, state };
  });
}

/** Format structured `ModelLoadProgress` into a compact MB / % / provider readout. */
export function formatModelLoadStats(progress: ModelLoadProgress): string {
  const providerSuffix = progress.executionProvider
    ? ` · ${formatExecutionProvider(progress.executionProvider)}`
    : '';

  if (progress.phase === 'downloading') {
    if (progress.totalBytes !== undefined && progress.totalBytes > 0) {
      const pct =
        progress.percent !== undefined
          ? Math.max(0, Math.min(100, Math.round(progress.percent)))
          : Math.min(100, Math.round((progress.loadedBytes / progress.totalBytes) * 100));
      return `Downloaded ${formatMegabytes(progress.loadedBytes)} / ${formatMegabytes(progress.totalBytes)} MB (${pct}%)${providerSuffix}`;
    }
    if (progress.loadedBytes > 0) {
      return `Downloaded ${formatMegabytes(progress.loadedBytes)} MB${providerSuffix}`;
    }
    return `Connecting to model host…${providerSuffix}`;
  }

  if (progress.phase === 'compiling') {
    return `Compiling model session${providerSuffix || ' · Initializing runtime'}`;
  }

  return `Model ready${providerSuffix}`;
}

/** Rough time left; coarse on purpose, since separation speed varies. */
export function formatRemaining(remainingSec: number): string {
  if (remainingSec < 50) return 'under a minute left';
  return `about ${Math.max(1, Math.round(remainingSec / 60))} min left`;
}

const ENGINE_LABELS = { webgpu: ' on GPU', wasm: ' on CPU', dsp: '' } as const;

/** Build the primary status headline for `SongImportController` snapshots. */
export function describeImportMessage(params: {
  readonly status: ImportStatus;
  readonly separatedSec: number;
  readonly modelProgress?: ModelLoadProgress;
  readonly totalDurationSec?: number;
  readonly provider?: 'webgpu' | 'wasm' | 'dsp';
  readonly errorMessage?: string;
}): string {
  switch (params.status) {
    case 'reading-file':
      return 'Reading your file…';
    case 'loading-model':
      return params.modelProgress?.message || 'Loading vocal-removal AI model…';
    case 'separating':
      return params.totalDurationSec !== undefined && params.totalDurationSec > 0
        ? `Removing vocals${ENGINE_LABELS[params.provider ?? 'dsp']} · ${formatTime(params.separatedSec)} / ${formatTime(params.totalDurationSec)}`
        : 'Removing vocals…';
    case 'syncing':
      return 'Finishing up & syncing lyrics…';
    case 'error':
      return params.errorMessage || 'That file could not be prepared.';
    case 'idle':
      return '';
  }
}

/** Derive the complete view model for `[data-testid="import-hud"]`. */
export function deriveImportHudViewModel(snap: ImportStatusViewInput): ImportHudViewModel {
  const stageStep = resolveImportStageStep(snap.status, snap.stageStep);
  const steps = buildPipelineSteps(stageStep, {
    ...(snap.modelReady !== undefined ? { modelReady: snap.modelReady } : {}),
    ...(snap.lyricsReady !== undefined ? { lyricsReady: snap.lyricsReady } : {}),
    ...(snap.status === 'loading-model' ? { isModelLoading: true } : {}),
    ...(snap.fileReady !== undefined ? { fileReady: snap.fileReady } : {}),
  });

  if (!snap.active) {
    return {
      visible: false,
      stageStep,
      steps,
      message: '',
      statsText: '',
      progressPercent: 0,
      indeterminate: false,
      indicatorTone: 'zinc',
      indicatorPulse: false,
      spinning: false,
      showStopAndSing: false,
      canStopAndSing: false,
    };
  }

  if (snap.aiSyncProgress) {
    const pct = Math.max(4, Math.min(100, Math.round(snap.aiSyncProgress.percent)));
    return {
      visible: true,
      stageStep: 5,
      steps: buildPipelineSteps(5, {
        modelReady: true,
        lyricsReady: true,
        fileReady: true,
      }),
      message: snap.aiSyncProgress.message,
      statsText: 'Step 5 of 5 · Word-by-word lyric alignment',
      progressPercent: snap.aiSyncProgress.indeterminate ? 100 : pct,
      indeterminate: snap.aiSyncProgress.indeterminate,
      indicatorTone: 'emerald',
      indicatorPulse: true,
      spinning: true,
      showStopAndSing: false,
      canStopAndSing: false,
    };
  }

  const message =
    snap.message ||
    describeImportMessage({
      status: snap.status,
      separatedSec: snap.separatedSec,
      ...(snap.modelProgress ? { modelProgress: snap.modelProgress } : {}),
      ...(snap.totalDurationSec !== undefined ? { totalDurationSec: snap.totalDurationSec } : {}),
      ...(snap.provider !== undefined ? { provider: snap.provider } : {}),
      ...(snap.errorMessage ? { errorMessage: snap.errorMessage } : {}),
    });

  // Steps without a measurable end (reading, syncing) shimmer at full width.
  let progressPercent = 100;
  let indeterminate = true;
  let statsText = 'Your file stays on this device';
  let indicatorTone: LiveStatusTone = 'violet';
  let indicatorPulse = true;
  let spinning = true;

  if (snap.status === 'loading-model') {
    indicatorTone = 'amber';
    spinning = true;
    const mp = snap.modelProgress;
    if (mp) {
      statsText = formatModelLoadStats(mp);
      if (mp.phase === 'downloading') {
        if (mp.percent !== undefined) {
          progressPercent = Math.max(2, Math.min(100, Math.round(mp.percent)));
          indeterminate = false;
        } else {
          progressPercent = 100;
          indeterminate = true;
        }
      } else if (mp.phase === 'compiling') {
        progressPercent = 100;
        indeterminate = true;
      } else {
        progressPercent = 100;
        indeterminate = false;
        spinning = false;
      }
    } else {
      progressPercent = 100;
      indeterminate = true;
      statsText = 'Preparing vocal removal…';
    }
  } else if (snap.status === 'separating') {
    indicatorTone = 'sky';
    const total = snap.totalDurationSec ?? 0;
    if (total > 0) {
      const percent = Math.min(100, Math.round((snap.separatedSec / total) * 100));
      const eta = snap.remainingSec !== undefined ? ` · ${formatRemaining(snap.remainingSec)}` : '';
      statsText = `${percent}% done${eta} · Your file stays on this device`;
      if (snap.separatedSec > 0) {
        progressPercent = Math.max(4, percent);
        indeterminate = false;
      }
    }
  } else if (snap.status === 'syncing') {
    indicatorTone = 'emerald';
  } else if (snap.status === 'error') {
    indicatorTone = 'rose';
    indicatorPulse = false;
    spinning = false;
    indeterminate = false;
    statsText = 'Choose another file to try again';
  }

  return {
    visible: true,
    stageStep,
    steps,
    message,
    statsText,
    progressPercent,
    indeterminate,
    indicatorTone,
    indicatorPulse,
    spinning,
    showStopAndSing: snap.status !== 'error',
    canStopAndSing: snap.status === 'separating' && snap.separatedSec > 0,
  };
}

/** Derive the compact, always-visible status pill state from import + playback + video status. */
export function deriveLiveStatusPill(input: LiveStatusPillInput): LiveStatusPillState {
  const { songImport, isPlaying, isLoadingTrack, hasStartedPlayback, videoStatus, backgroundModel } = input;

  if (songImport?.active) {
    if (songImport.aiSyncProgress) {
      const pct = Math.max(0, Math.min(100, Math.round(songImport.aiSyncProgress.percent)));
      return {
        label: songImport.aiSyncProgress.indeterminate ? 'Syncing lyrics…' : `Syncing lyrics (${pct}%)…`,
        tone: 'amber',
        pulse: true,
        spinning: true,
      };
    }
    switch (songImport.status) {
      case 'loading-model': {
        const mp = songImport.modelProgress;
        if (mp?.phase === 'compiling') {
          const compileLabel =
            mp.executionProvider === 'webgpu'
              ? 'Compiling WebGPU…'
              : mp.executionProvider === 'wasm'
                ? 'Preparing AI Model…'
                : mp.executionProvider === 'dsp'
                  ? 'Preparing Fast Mode…'
                  : 'Compiling AI Model…';
          return { label: compileLabel, tone: 'amber', pulse: true, spinning: true };
        }
        if (mp?.phase === 'downloading') {
          if (mp.percent !== undefined) {
            return {
              label: `Loading AI Model · ${Math.max(0, Math.min(100, Math.round(mp.percent)))}%`,
              tone: 'amber',
              pulse: true,
              spinning: true,
            };
          }
          if (mp.loadedBytes > 0) {
            return {
              label: `Loading AI Model · ${formatMegabytes(mp.loadedBytes)} MB`,
              tone: 'amber',
              pulse: true,
              spinning: true,
            };
          }
          return { label: 'Loading AI Model…', tone: 'amber', pulse: true, spinning: true };
        }
        if (mp?.phase === 'ready') {
          return { label: 'AI Model Ready', tone: 'emerald', pulse: false, spinning: false };
        }
        return { label: 'Loading AI Model…', tone: 'amber', pulse: true, spinning: true };
      }
      case 'reading-file':
        return { label: 'Reading File…', tone: 'violet', pulse: true, spinning: true };
      case 'separating': {
        const clock =
          songImport.totalDurationSec !== undefined && songImport.totalDurationSec > 0
            ? ` · ${formatTime(songImport.separatedSec)} / ${formatTime(songImport.totalDurationSec)}`
            : '';
        return { label: `Removing Vocals${clock}`, tone: 'sky', pulse: true, spinning: true };
      }
      case 'syncing':
        return { label: 'Syncing Lyrics…', tone: 'emerald', pulse: true, spinning: true };
      case 'error':
        return { label: 'Import Error', tone: 'rose', pulse: false, spinning: false };
      case 'idle':
        break;
    }
  }

  if (input.aiSyncLabel && input.aiSyncLabel.trim()) {
    return {
      label: input.aiSyncLabel.trim(),
      tone: 'amber',
      pulse: true,
      spinning: true,
    };
  }

  if (isLoadingTrack) {
    return { label: 'Loading Track…', tone: 'sky', pulse: true, spinning: true };
  }

  if (videoStatus === 'buffering') {
    return { label: 'Video Buffering…', tone: 'amber', pulse: true, spinning: true };
  }

  if (isPlaying) {
    if (videoStatus === 'playing') {
      return { label: 'Video Playing', tone: 'emerald', pulse: true, spinning: false };
    }
    if (videoStatus === 'loading') {
      return { label: 'Video Buffering…', tone: 'amber', pulse: true, spinning: true };
    }
    return { label: 'Playing · Ambient Stage', tone: 'violet', pulse: true, spinning: false };
  }

  if (hasStartedPlayback || videoStatus === 'paused') {
    if (!hasStartedPlayback && input.hasLoadedTrack) {
      return { label: 'Ready to Sing', tone: 'emerald', pulse: false, spinning: false };
    }
    return { label: 'Paused', tone: 'zinc', pulse: false, spinning: false };
  }

  if (input.hasLoadedTrack) {
    return { label: 'Ready to Sing', tone: 'emerald', pulse: false, spinning: false };
  }

  if (backgroundModel) {
    const mp = backgroundModel.progress;
    const isRoformer = backgroundModel.modelId === 'roformer-webgpu';
    const labelNoun = isRoformer ? 'RoFormer' : 'AI Model';
    if (!backgroundModel.ready && mp) {
      if (mp.phase === 'compiling') {
        return { label: `Compiling ${labelNoun}…`, tone: 'amber', pulse: true, spinning: true };
      }
      if (mp.phase === 'downloading') {
        if (mp.totalBytes !== undefined && mp.totalBytes > 0 && mp.percent !== undefined) {
          const pct = Math.max(0, Math.min(100, Math.round(mp.percent)));
          return {
            label: `Downloading ${labelNoun} · ${formatMegabytes(mp.loadedBytes)} / ${formatMegabytes(mp.totalBytes)} MB (${pct}%)`,
            tone: 'amber',
            pulse: true,
            spinning: true,
          };
        }
        if (mp.percent !== undefined) {
          return {
            label: `Downloading ${labelNoun} · ${Math.max(0, Math.min(100, Math.round(mp.percent)))}%`,
            tone: 'amber',
            pulse: true,
            spinning: true,
          };
        }
        if (mp.loadedBytes > 0) {
          return {
            label: `Downloading ${labelNoun} · ${formatMegabytes(mp.loadedBytes)} MB`,
            tone: 'amber',
            pulse: true,
            spinning: true,
          };
        }
        return { label: `Downloading ${labelNoun}…`, tone: 'amber', pulse: true, spinning: true };
      }
    }
    if (backgroundModel.ready) {
      if (backgroundModel.isPreviewDsp || backgroundModel.provider === 'dsp') {
        return { label: 'Fast Mode', tone: 'emerald', pulse: false, spinning: false };
      }
      return {
        label: isRoformer ? 'RoFormer Ready' : 'AI Ready',
        tone: 'emerald',
        pulse: false,
        spinning: false,
      };
    }
  }

  return { label: 'Ready', tone: 'emerald', pulse: false, spinning: false };
}

/** Derive an inline human-readable pitch cue (`On Pitch`, `Slightly Flat`, `Slightly Sharp`, `Rap Hit`). */
export function derivePitchCue(result: FrameScoreResult | null): PitchCueState {
  if (!result || result.grade === 'inactive') {
    return { label: 'Listening', tone: 'zinc' };
  }
  if (result.grade === 'rap-hit') {
    return { label: 'Rap Hit', tone: 'violet' };
  }
  if (result.grade === 'perfect') {
    return { label: 'On Pitch', tone: 'emerald' };
  }
  if (result.semitoneError !== null) {
    const absErr = Math.abs(result.semitoneError);
    if (result.semitoneError < -0.35) {
      return {
        label: absErr >= 1.5 ? `Flat ${result.semitoneError.toFixed(1)} st` : 'Slightly Flat',
        tone: result.grade === 'miss' ? 'rose' : 'amber',
      };
    }
    if (result.semitoneError > 0.35) {
      return {
        label: absErr >= 1.5 ? `Sharp +${result.semitoneError.toFixed(1)} st` : 'Slightly Sharp',
        tone: result.grade === 'miss' ? 'rose' : 'amber',
      };
    }
  }
  if (result.grade === 'good') {
    return { label: 'On Pitch', tone: 'sky' };
  }
  if (result.grade === 'ok') {
    return { label: 'Close', tone: 'amber' };
  }
  return { label: 'Off Pitch', tone: 'rose' };
}

/** Compute an integer 0..100 accuracy percentage for the circular SVG Accuracy Ring (`null` before any scored frames). */
export function computeSessionAccuracyPercent(score: SessionScoreState): number | null {
  const { perfect, good, ok, miss } = score.counts;
  const total = perfect + good + ok + miss;
  if (total === 0) {
    return null;
  }
  const weighted = perfect * 1.0 + good * 0.8 + ok * 0.45;
  return Math.max(0, Math.min(100, Math.round((weighted / total) * 100)));
}
