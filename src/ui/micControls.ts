/**
 * Live microphone lifecycle, Speaker Mode (AEC), Bluetooth headset warning,
 * and `±200 ms` Mic Sync calibration controller (persisted locally).
 */

import { detectDevice, setMicrophoneInUse } from '../audio';
import { LiveMicTracker } from '../pitch';
import type { MicPitchSample } from '../types/karaoke';
import { setSignedMsText, setTogglePillState, showStageToast, type StageDomRefs } from './stageView';

const MIC_LATENCY_LIMIT_MS = 200;
const MIC_LATENCY_STORAGE_KEY = 'mikrofun:micLatencyMs:v1';

/** Owns the dedicated microphone `AudioContext`, `LiveMicTracker`, and mic control states. */
export class MicSessionController {
  private readonly refs: StageDomRefs;
  private readonly getSongTimeSec: () => number;
  private readonly onSample: (sample: MicPitchSample) => void;

  private audioCtx: AudioContext | null = null;
  private tracker: LiveMicTracker | null = null;
  private speakerEchoCancellation = true;
  private manualOffsetMs = loadSavedMicLatencyMs();

  public constructor(
    refs: StageDomRefs,
    getSongTimeSec: () => number,
    onSample: (sample: MicPitchSample) => void,
  ) {
    this.refs = refs;
    this.getSongTimeSec = getSongTimeSec;
    this.onSample = onSample;
    setTogglePillState(this.refs.speakerModeBtn, this.speakerEchoCancellation, 'sky');
    this.refs.speakerModeBtn.textContent = this.speakerEchoCancellation ? 'Speaker Mode · On' : 'Speaker Mode';
    this.syncLatencyUi();
  }

  /** Return true when live microphone pitch tracking is actively running. */
  public isActive(): boolean {
    return Boolean(this.tracker?.isRunning());
  }

  /** Toggle live microphone pitch tracking on or off. Returns `true` when mic is now active. */
  public async toggle(): Promise<boolean> {
    if (this.tracker?.isRunning()) {
      this.stop();
      return false;
    }

    try {
      setMicrophoneInUse(true);
      const ctx = new AudioContext({ latencyHint: 'interactive' });
      this.audioCtx = ctx;
      const tracker = new LiveMicTracker(ctx, this.getSongTimeSec, {
        config: {
          echoCancellation: this.speakerEchoCancellation,
          manualOffsetMs: this.manualOffsetMs,
        },
        onSample: this.onSample,
        onHardwareWarning: (warning) => showStageToast(this.refs.toastContainer, warning, 'warning'),
      });
      await tracker.start();
      this.tracker = tracker;

      const label = tracker.getActiveDeviceLabel();
      this.refs.micDotEl.className = 'w-2 h-2 rounded-full bg-emerald-400 animate-pulse';
      this.refs.micLabelEl.textContent = label ? `Mic On · ${label.slice(0, 18)}` : 'Mic On';
      setTogglePillState(this.refs.micToggleBtn, true, 'emerald');
      return true;
    } catch (err) {
      this.stop();
      showStageToast(this.refs.toastContainer, describeMicError(err), 'error');
      return false;
    }
  }

  /** Toggle Speaker Mode (`echoCancellation: true`) and restart mic if currently live. */
  public toggleSpeakerMode(): void {
    this.speakerEchoCancellation = !this.speakerEchoCancellation;
    setTogglePillState(this.refs.speakerModeBtn, this.speakerEchoCancellation, 'sky');
    this.refs.speakerModeBtn.textContent = this.speakerEchoCancellation ? 'Speaker Mode · On' : 'Speaker Mode';
    if (this.tracker?.isRunning()) {
      this.stop();
      void this.toggle();
    }
  }

  /** Set manual microphone latency calibration directly within `[-200 ms, +200 ms]` and persist. */
  public setLatencyMs(ms: number): void {
    if (!Number.isFinite(ms)) return;
    const clamped = Math.max(
      -MIC_LATENCY_LIMIT_MS,
      Math.min(MIC_LATENCY_LIMIT_MS, Math.round(ms / 10) * 10),
    );
    this.manualOffsetMs = clamped;
    this.tracker?.setManualOffsetMs(this.manualOffsetMs);
    saveMicLatencyMs(this.manualOffsetMs);
    this.syncLatencyUi();
  }

  /** Nudge manual microphone latency calibration within `[-200 ms, +200 ms]`. */
  public nudgeLatencyMs(deltaMs: number): void {
    this.setLatencyMs(this.manualOffsetMs + deltaMs);
  }

  /** Stop microphone capture and release its `AudioContext` and media tracks. */
  public stop(): void {
    this.tracker?.stop();
    this.tracker = null;
    setMicrophoneInUse(false);
    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => undefined);
      this.audioCtx = null;
    }
    this.refs.micDotEl.className = 'w-2 h-2 rounded-full bg-zinc-500';
    this.refs.micLabelEl.textContent = 'Mic Off';
    setTogglePillState(this.refs.micToggleBtn, false);
  }

  private syncLatencyUi(): void {
    this.refs.micLatencySlider.value = `${this.manualOffsetMs}`;
    setSignedMsText(this.refs.micLatencyValueEl, this.manualOffsetMs);
    this.refs.micLatencyValueEl.className =
      this.manualOffsetMs !== 0
        ? 'font-mono tabular-nums text-xs text-violet-300'
        : 'font-mono tabular-nums text-xs text-zinc-300';
    this.refs.micLatencyResetBtn.classList.toggle('hidden', this.manualOffsetMs === 0);
  }
}

/** Explain why the microphone did not start, and what the user can do about it. */
export function describeMicError(err: unknown, isIos = detectDevice().isIos): string {
  const name = err instanceof Error || err instanceof DOMException ? err.name : '';
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return isIos
      ? 'The microphone is blocked. In Safari, open the page menu in the address bar → Website Settings → Microphone → Allow, then reload. If you opened this page inside another app, open it in Safari instead.'
      : "The microphone is blocked. Allow it in your browser's site settings (next to the address bar), then try again.";
  }
  if (name === 'NotFoundError') return 'No microphone was found.';
  if (name === 'NotReadableError') return 'Another app is using the microphone. Close it and try again.';
  return err instanceof Error && err.message ? err.message : 'Unable to start microphone.';
}

function loadSavedMicLatencyMs(): number {
  try {
    const raw = window.localStorage.getItem(MIC_LATENCY_STORAGE_KEY);
    if (!raw) return 0;
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return 0;
    return Math.max(-MIC_LATENCY_LIMIT_MS, Math.min(MIC_LATENCY_LIMIT_MS, Math.round(parsed / 10) * 10));
  } catch {
    return 0;
  }
}

function saveMicLatencyMs(ms: number): void {
  try {
    if (ms === 0) {
      window.localStorage.removeItem(MIC_LATENCY_STORAGE_KEY);
    } else {
      window.localStorage.setItem(MIC_LATENCY_STORAGE_KEY, `${ms}`);
    }
  } catch {
    // Ignore storage quota / private browsing errors.
  }
}
