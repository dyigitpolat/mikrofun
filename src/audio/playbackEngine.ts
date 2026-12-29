/**
 * Sample-accurate Web Audio master clock and stem mixer for karaoke playback.
 *
 * Plays complete instrumental, isolated vocal, and optional original mix buffers with
 * lockstep start/pause/seek and 15 ms click-free gain crossfades.
 */

import { claimPlaybackSession } from './audioSession';

const CROSSFADE_SEC = 0.015;
/** How long to wait for the audio hardware before starting anyway; it catches up when ready. */
const RESUME_WAIT_MS = 600;
const MAX_GUIDE_VOCAL_LEVEL = 0.4;

/** Active audio monitoring mode for instant A/B listening on the karaoke stage. */
export type PlaybackMonitorMode = 'karaoke' | 'original' | 'vocals-only';

/** URLs for loading a pre-separated Demo or remote track in full-track mode. */
export interface TrackAudioUrls {
  readonly instrumentalUrl: string;
  readonly vocalsUrl: string;
  readonly originalUrl?: string;
}

/** Pre-decoded Web Audio buffers for full-track mode (freshly separated or restored from OPFS). */
export interface TrackAudioBuffers {
  readonly instrumental: AudioBuffer;
  readonly vocals: AudioBuffer;
  readonly original?: AudioBuffer;
}

/**
 * Web Audio master clock & multi-stem mixer for karaoke playback.
 */
export class KaraokePlaybackEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private instrumentalGain: GainNode | null = null;
  private vocalGain: GainNode | null = null;
  private originalGain: GainNode | null = null;

  // Full-track mode state
  private fullBuffers: TrackAudioBuffers | null = null;
  private activeSources: AudioBufferSourceNode[] = [];
  private isPlaying = false;
  private playStartCtxTime = 0;
  private pausedOffsetSec = 0;

  // Mixer parameters
  private masterVolume = 0.9;
  private guideVocalLevel = 0.0;
  private monitorMode: PlaybackMonitorMode = 'karaoke';

  private ensureAudioGraph(): AudioContext {
    if (this.ctx && this.ctx.state !== 'closed') {
      return this.ctx;
    }
    const ctx = new AudioContext({ latencyHint: 'interactive' });
    const master = ctx.createGain();
    const inst = ctx.createGain();
    const voc = ctx.createGain();
    const orig = ctx.createGain();

    master.gain.value = this.masterVolume;
    inst.connect(master);
    voc.connect(master);
    orig.connect(master);
    master.connect(ctx.destination);

    ctx.addEventListener('statechange', () => {
      if (this.isPlaying && ctx.state !== 'running' && ctx.state !== 'closed') void this.wake();
    });

    this.ctx = ctx;
    this.masterGain = master;
    this.instrumentalGain = inst;
    this.vocalGain = voc;
    this.originalGain = orig;
    this.applyMixerGains(true);
    return ctx;
  }

  /** Load full-track stereo stems by fetching and decoding MP3/WAV URLs in parallel. */
  async loadFromUrls(urls: TrackAudioUrls): Promise<number> {
    this.stopAllSources();

    const ctx = this.ensureAudioGraph();
    const [instrumental, vocals, original] = await Promise.all([
      fetchAndDecode(ctx, urls.instrumentalUrl),
      fetchAndDecode(ctx, urls.vocalsUrl),
      urls.originalUrl ? fetchAndDecode(ctx, urls.originalUrl) : Promise.resolve(undefined),
    ]);

    this.fullBuffers = {
      instrumental,
      vocals,
      ...(original ? { original } : {}),
    };
    this.pausedOffsetSec = 0;
    this.isPlaying = false;
    this.applyMixerGains(true);
    return instrumental.duration;
  }

  /** Load full-track stereo stems directly from decoded `AudioBuffer`s (e.g. OPFS cache). */
  loadFromBuffers(buffers: TrackAudioBuffers): number {
    this.stopAllSources();
    this.ensureAudioGraph();

    this.fullBuffers = buffers;
    this.pausedOffsetSec = 0;
    this.isPlaying = false;
    this.applyMixerGains(true);
    return buffers.instrumental.duration;
  }

  /** Stop playback and drop the loaded song so nothing is left to play. */
  unload(): void {
    this.stopAllSources();
    this.fullBuffers = null;
    this.pausedOffsetSec = 0;
    this.isPlaying = false;
  }

  /**
   * Get the audio hardware running. Call it directly from a tap, before waiting on anything else:
   * iOS only allows sound that starts from one. iOS also reports `interrupted` after calls, screen
   * locks, or a microphone starting, and needs the same nudge then.
   *
   * Song time follows the audio clock, so if the hardware takes longer than expected the song
   * simply waits at its current position instead of running ahead in silence.
   */
  async wake(): Promise<void> {
    claimPlaybackSession();
    const ctx = this.ensureAudioGraph();
    if (ctx.state === 'running') return;
    await Promise.race([
      ctx.resume().catch(() => undefined),
      new Promise((resolve) => setTimeout(resolve, RESUME_WAIT_MS)),
    ]);
  }

  /** Start or resume playback (must be called inside a user gesture on first play). */
  async play(): Promise<void> {
    await this.wake();
    if (!this.fullBuffers || this.isPlaying) {
      return;
    }
    this.startFullTrackAt(this.pausedOffsetSec);
  }

  /** Pause playback while preserving the exact song playhead position. */
  async pause(): Promise<void> {
    if (!this.ctx) {
      return;
    }
    if (!this.isPlaying) {
      return;
    }
    this.pausedOffsetSec = this.getCurrentTime();
    this.stopAllSources();
    this.isPlaying = false;
  }

  /** Seek to `timeSec`. */
  seek(timeSec: number): void {
    if (!this.fullBuffers) {
      return;
    }
    const clamped = Math.max(0, Math.min(timeSec, this.fullBuffers.instrumental.duration));
    this.pausedOffsetSec = clamped;
    if (this.isPlaying) {
      this.startFullTrackAt(clamped);
    }
  }

  /** Sample-accurate song playhead in seconds driven by `AudioContext.currentTime`. */
  getCurrentTime(): number {
    if (!this.ctx) {
      return this.pausedOffsetSec;
    }
    if (!this.isPlaying) {
      return this.pausedOffsetSec;
    }
    const elapsed = this.ctx.currentTime - this.playStartCtxTime;
    const duration = this.fullBuffers?.instrumental.duration ?? elapsed;
    return Math.max(0, Math.min(this.pausedOffsetSec + elapsed, duration));
  }

  getDuration(): number {
    return this.fullBuffers?.instrumental.duration ?? 0;
  }

  getIsPlaying(): boolean {
    return this.isPlaying;
  }

  /** Return Web Audio `baseLatency + outputLatency` in seconds for live mic sync calibration. */
  getLatencyCompensationSec(): number {
    if (!this.ctx) {
      return 0;
    }
    const base = typeof this.ctx.baseLatency === 'number' ? this.ctx.baseLatency : 0;
    const output = typeof this.ctx.outputLatency === 'number' ? this.ctx.outputLatency : 0;
    return Math.max(0, base + output);
  }

  /** Set guide vocal blend level in `[0, 0.4]` (40% max so lead stays a subtle pitch guide). */
  setGuideVocalLevel(level: number): void {
    this.guideVocalLevel = Math.max(0, Math.min(MAX_GUIDE_VOCAL_LEVEL, level));
    this.applyMixerGains(false);
  }

  /** Switch between `'karaoke'` (inst + guide vocal), `'original'` (A/B), and `'vocals-only'`. */
  setPlaybackMode(mode: PlaybackMonitorMode): void {
    this.monitorMode = mode;
    this.applyMixerGains(false);
  }

  setMasterVolume(volume: number): void {
    this.masterVolume = Math.max(0, Math.min(1, volume));
    if (this.ctx && this.masterGain) {
      rampGain(this.masterGain.gain, this.masterVolume, this.ctx.currentTime, CROSSFADE_SEC);
    }
  }

  /** Stop playback, release all audio nodes, and close the AudioContext. */
  async destroy(): Promise<void> {
    this.stopAllSources();
    this.fullBuffers = null;
    this.isPlaying = false;
    this.pausedOffsetSec = 0;

    if (this.ctx && this.ctx.state !== 'closed') {
      await this.ctx.close().catch(() => undefined);
    }
    this.ctx = null;
    this.masterGain = null;
    this.instrumentalGain = null;
    this.vocalGain = null;
    this.originalGain = null;
  }

  private startFullTrackAt(offsetSec: number): void {
    if (!this.ctx || !this.fullBuffers || !this.instrumentalGain || !this.vocalGain || !this.originalGain) {
      return;
    }
    this.stopAllSources();

    const startAt = this.ctx.currentTime + 0.02;
    const instNode = this.ctx.createBufferSource();
    instNode.buffer = this.fullBuffers.instrumental;
    instNode.connect(this.instrumentalGain);

    const vocNode = this.ctx.createBufferSource();
    vocNode.buffer = this.fullBuffers.vocals;
    vocNode.connect(this.vocalGain);

    const nodes: AudioBufferSourceNode[] = [instNode, vocNode];
    if (this.fullBuffers.original) {
      const origNode = this.ctx.createBufferSource();
      origNode.buffer = this.fullBuffers.original;
      origNode.connect(this.originalGain);
      nodes.push(origNode);
    }

    for (const node of nodes) {
      node.start(startAt, offsetSec);
    }

    this.activeSources = nodes;
    this.playStartCtxTime = startAt;
    this.pausedOffsetSec = offsetSec;
    this.isPlaying = true;

    instNode.onended = () => {
      if (this.isPlaying && this.getCurrentTime() >= (this.fullBuffers?.instrumental.duration ?? 0) - 0.05) {
        this.isPlaying = false;
        this.pausedOffsetSec = 0;
      }
    };
  }

  private applyMixerGains(immediate: boolean): void {
    if (!this.ctx || !this.instrumentalGain || !this.vocalGain || !this.originalGain) {
      return;
    }
    const hasOriginal = Boolean(this.fullBuffers?.original);
    let instTarget = 1.0;
    let vocTarget = this.guideVocalLevel;
    let origTarget = 0.0;

    if (this.monitorMode === 'vocals-only') {
      instTarget = 0.0;
      vocTarget = 1.0;
      origTarget = 0.0;
    } else if (this.monitorMode === 'original') {
      if (hasOriginal) {
        instTarget = 0.0;
        vocTarget = 0.0;
        origTarget = 1.0;
      } else {
        // Fallback A/B when no separate original buffer is loaded: re-sum `inst + vocals`.
        instTarget = 1.0;
        vocTarget = 1.0;
        origTarget = 0.0;
      }
    }

    const now = this.ctx.currentTime;
    const ramp = immediate ? 0 : CROSSFADE_SEC;
    rampGain(this.instrumentalGain.gain, instTarget, now, ramp);
    rampGain(this.vocalGain.gain, vocTarget, now, ramp);
    rampGain(this.originalGain.gain, origTarget, now, ramp);
  }

  private stopAllSources(): void {
    for (const node of this.activeSources) {
      node.onended = null;
      try {
        node.stop();
        node.disconnect();
      } catch {
        // Ignore sources that already finished naturally.
      }
    }
    this.activeSources = [];
  }
}

function rampGain(param: AudioParam, target: number, now: number, rampSec: number): void {
  param.cancelScheduledValues(now);
  if (rampSec <= 0) {
    param.setValueAtTime(target, now);
    return;
  }
  param.setValueAtTime(param.value, now);
  param.linearRampToValueAtTime(target, now + rampSec);
}

async function fetchAndDecode(ctx: AudioContext, url: string): Promise<AudioBuffer> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch audio asset (${response.status}): ${url}`);
  }
  const arrayBuffer = await response.arrayBuffer();
  return ctx.decodeAudioData(arrayBuffer);
}
