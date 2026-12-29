/**
 * Real-time microphone pitch tracker powered by Web Audio `AudioWorklet` + MPM.
 *
 * Key real-world audio protections built in:
 * - Always defaults `noiseSuppression: false` and `autoGainControl: false` because
 *   browser NS attenuates sustained sung/falsetto notes and AGC flattens dynamics.
 * - Detects Bluetooth headset labels (AirPods, Hands-Free, WH-1000, Buds, etc.)
 *   and warns the UI before A2DP -> HFP mono degradation + 150–250 ms lag ruins UX.
 * - Connects `MicSource -> Worklet -> GainNode(0) -> ctx.destination` so Chromium
 *   and WebKit continuously pull audio quanta with zero audible mic loopback.
 */

import type { MicConfig, MicPitchSample } from '../types/karaoke';
import {
  DEFAULT_MAX_SINGING_HZ,
  DEFAULT_MIN_SINGING_HZ,
  MedianPitchSmoother,
  clarityThresholdForHz,
  hzToMidi,
} from './mpm';

/** Half of a 1024-sample window at 48 kHz (~10.7 ms) plus ring hop framing (~10.3 ms) ≈ 21 ms. */
export const WORKLET_ANALYSIS_LATENCY_SEC = 0.021;

/** Default safe microphone configuration for wired headphones & desktop karaoke. */
export const DEFAULT_MIC_CONFIG: MicConfig = {
  noiseSuppression: false,
  autoGainControl: false,
  echoCancellation: false,
  manualOffsetMs: 0,
  dspLatencyMs: 0,
};

/** Substrings commonly present in Bluetooth / HFP audio input device labels. */
const BLUETOOTH_LABEL_PATTERNS: readonly RegExp[] = [
  /airpods/i,
  /hands[- ]?free/i,
  /bluetooth/i,
  /wh-1000/i,
  /wf-1000/i,
  /\bbuds\b/i,
  /bose\s*(qc|quietcomfort)/i,
  /\bjabra\b/i,
  /headset\s*\(sco\)/i,
];

/** Track which `AudioContext` instances already loaded the MPM worklet module. */
const loadedContexts = new WeakSet<AudioContext>();

/** Shape of messages posted by `public/worklets/mpm-processor.js`. */
interface WorkletPitchMessage {
  readonly f0Hz: number;
  readonly clarity: number;
  readonly rms: number;
  readonly timestampSec: number;
}

/** Configuration callbacks for `LiveMicTracker`. */
export interface LiveMicTrackerOptions {
  /** Partial mic & latency configuration merged over `DEFAULT_MIC_CONFIG`. */
  readonly config?: Partial<MicConfig>;
  /** URL of the AudioWorklet processor script (default: `'/worklets/mpm-processor.js'`). */
  readonly workletUrl?: string;
  /** Invoked on every ~5.3 ms worklet hop with a latency-compensated `MicPitchSample`. */
  readonly onSample: (sample: MicPitchSample) => void;
  /** Invoked when a Bluetooth/HFP mic is detected (advises wired headphones or built-in mic). */
  readonly onHardwareWarning?: (warning: string) => void;
}

/**
 * Inspect an input track label for known Bluetooth headset identifiers.
 * Returns a user-facing warning message if detected, or `null` for wired/built-in mics.
 */
export function detectBluetoothMicWarning(deviceLabel: string): string | null {
  if (!deviceLabel) return null;
  const matched = BLUETOOTH_LABEL_PATTERNS.some((pattern) => pattern.test(deviceLabel));
  if (!matched) return null;
  return (
    `Bluetooth mic detected ("${deviceLabel}"). Opening a Bluetooth headset mic drops ` +
    `music to mono call quality (HFP) and adds 150–250 ms lag. For best audio, switch ` +
    `mic input to your built-in laptop mic or plug in wired headphones.`
  );
}

/**
 * Compute total round-trip latency compensation in seconds from `AudioContext` properties,
 * worklet analysis framing (`21 ms`), manual user calibration, and any DSP worklet delay.
 */
export function computeTotalLatencySec(
  audioContext: Pick<AudioContext, 'baseLatency' | 'outputLatency'>,
  config: Pick<MicConfig, 'manualOffsetMs' | 'dspLatencyMs'>,
): number {
  const base = Number.isFinite(audioContext.baseLatency) ? audioContext.baseLatency : 0;
  const output = Number.isFinite(audioContext.outputLatency) ? audioContext.outputLatency : 0;
  const manual = config.manualOffsetMs / 1000;
  const dsp = config.dspLatencyMs / 1000;
  return Math.max(0, base + output + WORKLET_ANALYSIS_LATENCY_SEC + manual + dsp);
}

/**
 * Read the audio device's latency, leaving out `outputLatency` in Firefox: with a microphone
 * open, reading it there can deadlock the audio backend and freeze the page (seen on Linux with
 * Firefox 162). The user can still correct for it with the Mic Sync slider.
 */
export function readDeviceLatency(
  audioContext: Pick<AudioContext, 'baseLatency' | 'outputLatency'>,
  userAgent: string = navigator.userAgent,
): Pick<AudioContext, 'baseLatency' | 'outputLatency'> {
  return /\bFirefox\//.test(userAgent)
    ? { baseLatency: audioContext.baseLatency, outputLatency: 0 }
    : audioContext;
}

/**
 * Manages live browser microphone capture, AudioWorklet MPM pitch tracking,
 * Bluetooth headset detection, and latency-compensated timestamping.
 */
export class LiveMicTracker {
  private readonly ctx: AudioContext;
  private readonly getSongTimeSec: () => number;
  private readonly workletUrl: string;
  private readonly onSample: (sample: MicPitchSample) => void;
  private readonly onHardwareWarning?: (warning: string) => void;
  private readonly smoother = new MedianPitchSmoother();

  private config: MicConfig;
  private stream: MediaStream | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private silentSink: GainNode | null = null;
  private activeDeviceLabel = '';
  private running = false;

  public constructor(
    audioContext: AudioContext,
    getSongTimeSec: () => number,
    options: LiveMicTrackerOptions,
  ) {
    this.ctx = audioContext;
    this.getSongTimeSec = getSongTimeSec;
    this.workletUrl = options.workletUrl ?? './worklets/mpm-processor.js';
    this.onSample = options.onSample;
    this.onHardwareWarning = options.onHardwareWarning;
    this.config = { ...DEFAULT_MIC_CONFIG, ...options.config };
  }

  /** Whether microphone capture and pitch tracking are currently active. */
  public isRunning(): boolean {
    return this.running;
  }

  /** Label of the currently active microphone track (empty when stopped). */
  public getActiveDeviceLabel(): string {
    return this.activeDeviceLabel;
  }

  /** Current total latency compensation in milliseconds. */
  public getTotalLatencyMs(): number {
    return Math.round(computeTotalLatencySec(readDeviceLatency(this.ctx), this.config) * 1000);
  }

  /** Update manual user calibration offset in milliseconds (takes effect immediately). */
  public setManualOffsetMs(ms: number): void {
    this.config = { ...this.config, manualOffsetMs: ms };
  }

  /** Update extra algorithmic DSP latency (e.g. +70 ms when WSOLA key transpose is active). */
  public setDspLatencyMs(ms: number): void {
    this.config = { ...this.config, dspLatencyMs: ms };
  }

  /** Start microphone capture and connect the zero-loopback MPM AudioWorklet graph. */
  public async start(): Promise<void> {
    if (this.running) return;
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      throw new Error(
        'Microphone capture requires a secure context (HTTPS or localhost) and browser getUserMedia support.',
      );
    }

    try {
      const audioConstraints: MediaTrackConstraints = {
        noiseSuppression: this.config.noiseSuppression,
        autoGainControl: this.config.autoGainControl,
        echoCancellation: this.config.echoCancellation,
        ...(this.config.deviceId ? { deviceId: { exact: this.config.deviceId } } : {}),
      };

      // Ask for the microphone and wake the audio context in the same breath as the user's tap.
      // Waiting for one before the other lets the tap expire, and Safari then refuses.
      const pendingStream = navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
      const pendingResume = this.ctx.resume().catch(() => undefined);
      const stream = await pendingStream;
      this.stream = stream;
      await pendingResume;
      if (this.ctx.state !== 'running') {
        // The permission prompt or the switch to recording can interrupt audio on iOS.
        await this.ctx.resume();
      }

      const audioTrack = stream.getAudioTracks()[0];
      this.activeDeviceLabel = audioTrack?.label ?? '';
      const btWarning = detectBluetoothMicWarning(this.activeDeviceLabel);
      if (btWarning && this.onHardwareWarning) {
        this.onHardwareWarning(btWarning);
      }

      if (!loadedContexts.has(this.ctx)) {
        await this.ctx.audioWorklet.addModule(this.workletUrl);
        loadedContexts.add(this.ctx);
      }

      const sourceNode = this.ctx.createMediaStreamSource(stream);
      const workletNode = new AudioWorkletNode(this.ctx, 'mpm-pitch-processor', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
      });
      // Route through a 0-gain sink to destination so WebKit/Chromium continuously pulls
      // audio quanta without feeding the user's voice back into speakers/headphones.
      const silentSink = this.ctx.createGain();
      silentSink.gain.value = 0;

      workletNode.port.onmessage = (event: MessageEvent<WorkletPitchMessage>) => {
        this.handleWorkletMessage(event.data);
      };

      sourceNode.connect(workletNode);
      workletNode.connect(silentSink);
      silentSink.connect(this.ctx.destination);

      this.sourceNode = sourceNode;
      this.workletNode = workletNode;
      this.silentSink = silentSink;
      this.smoother.reset();
      this.running = true;
    } catch (err) {
      this.stop();
      throw err instanceof Error ? err : new Error(String(err));
    }
  }

  /** Stop microphone capture, disconnect all audio nodes, and release hardware mic tracks. */
  public stop(): void {
    this.running = false;
    this.activeDeviceLabel = '';
    this.smoother.reset();

    if (this.workletNode) {
      this.workletNode.port.onmessage = null;
      this.workletNode.disconnect();
      this.workletNode = null;
    }
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }
    if (this.silentSink) {
      this.silentSink.disconnect();
      this.silentSink = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
  }

  private handleWorkletMessage(msg: WorkletPitchMessage): void {
    if (!this.running) return;

    const smoothedHz = this.smoother.push(msg.f0Hz);
    const voiced =
      smoothedHz >= DEFAULT_MIN_SINGING_HZ &&
      smoothedHz <= DEFAULT_MAX_SINGING_HZ &&
      msg.clarity >= clarityThresholdForHz(smoothedHz);

    // Account for AudioContext + worklet + manual latency and any MessagePort queueing delay.
    const portDelaySec = Math.max(0, Math.min(0.08, this.ctx.currentTime - msg.timestampSec));
    const totalLatencySec =
      computeTotalLatencySec(readDeviceLatency(this.ctx), this.config) + portDelaySec;
    const compensatedSongTimeSec = Math.max(0, this.getSongTimeSec() - totalLatencySec);

    this.onSample({
      songTimeSec: compensatedSongTimeSec,
      frequencyHz: voiced ? smoothedHz : 0,
      midi: voiced ? hzToMidi(smoothedHz) : 0,
      clarity: msg.clarity,
      rms: msg.rms,
      voiced,
    });
  }
}
