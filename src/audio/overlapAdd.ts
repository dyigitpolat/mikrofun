/**
 * COLA-compliant Hann overlap-add stitching and anti-aliased 16 kHz mono downsampling.
 *
 * Why symmetric half-sample-shifted Hann crossfade ramps:
 * For any sample index `j` in `[0, overlapSamples)`, setting:
 *   fadeIn(j)  = 0.5 * (1 - cos(pi * (j + 0.5) / overlapSamples))
 *   fadeOut(j) = 0.5 * (1 + cos(pi * (j + 0.5) / overlapSamples))
 * guarantees `fadeIn(j) + fadeOut(j) === 1.0` to IEEE-754 float precision at every
 * single overlapping sample. Consecutive chunks stitch with zero clicks or amplitude dips.
 */

import type { SeparatedChunk } from '../types/karaoke';

const TARGET_ANALYSIS_SR = 16000;

/**
 * Create a COLA-compliant raised-cosine (Hann) crossfade window of `length` samples.
 *
 * - `[0, overlapSamples)` ramps smoothly from 0 -> 1 (or stays 1.0 when `skipFadeIn` is true).
 * - `[overlapSamples, length - overlapSamples)` stays flat at 1.0.
 * - `[length - overlapSamples, length)` ramps smoothly from 1 -> 0 (or stays 1.0 when `skipFadeOut` is true).
 */
export function createCrossfadeWindow(
  length: number,
  overlapSamples: number,
  skipFadeIn = false,
  skipFadeOut = false
): Float32Array {
  if (length <= 0) {
    return new Float32Array(0);
  }
  const clampedOverlap = Math.max(0, Math.min(overlapSamples, Math.floor(length / 2)));
  const window = new Float32Array(length);
  window.fill(1.0);

  if (clampedOverlap === 0) {
    return window;
  }

  for (let i = 0; i < clampedOverlap; i++) {
    const theta = (Math.PI * (i + 0.5)) / clampedOverlap;
    if (!skipFadeIn) {
      window[i] = 0.5 * (1.0 - Math.cos(theta));
    }
    if (!skipFadeOut) {
      window[length - clampedOverlap + i] = 0.5 * (1.0 + Math.cos(theta));
    }
  }

  return window;
}

/**
 * Builds a song's vocal and backing stems from overlapping separated chunks.
 *
 * Only the vocals are stitched. The crossfades sum to exactly 1, so the backing track is the
 * original minus the stitched vocals, and it is computed inside the original's own buffer at the
 * end. That keeps a long song in memory twice (original + vocals) rather than four times, which
 * phones cannot afford.
 */
export class StemBuilder {
  private readonly song: AudioBuffer;
  private readonly vocals: AudioBuffer;
  private readonly overlapSamples: number;
  private chunkCount = 0;
  private finishedSamples = 0;

  /** `song` must be stereo. It is overwritten by `finish()`. */
  constructor(song: AudioBuffer, overlapSec: number) {
    this.song = song;
    this.overlapSamples = Math.max(0, Math.round(overlapSec * song.sampleRate));
    this.vocals = createStereoBuffer(song.length, song.sampleRate);
  }

  /**
   * Add a chunk's vocals at its `startSec` using Hann overlap-add. The first chunk skips its
   * fade-in and the last its fade-out, so the song's opening and ending keep their full level.
   */
  addChunk(chunk: SeparatedChunk, isLastChunk: boolean): void {
    const start = Math.max(0, Math.round(chunk.startSec * this.song.sampleRate));
    const length = Math.min(
      chunk.vocalLeft.length,
      chunk.vocalRight.length,
      this.song.length - start
    );
    if (length <= 0) {
      return;
    }
    const isFirstChunk = this.chunkCount === 0 && start === 0;
    const window = createCrossfadeWindow(length, this.overlapSamples, isFirstChunk, isLastChunk);
    const channels = [chunk.vocalLeft, chunk.vocalRight];
    channels.forEach((source, channel) => {
      const target = this.vocals.getChannelData(channel);
      for (let i = 0; i < length; i++) {
        target[start + i] = (target[start + i] ?? 0) + (source[i] ?? 0) * (window[i] ?? 1);
      }
    });
    this.finishedSamples = Math.max(this.finishedSamples, start + length);
    this.chunkCount += 1;
  }

  /**
   * Return the finished stems. If separation stopped early they end there, fading out over the
   * final crossfade. The builder must not be used afterwards.
   */
  finish(): { instrumental: AudioBuffer; vocals: AudioBuffer } {
    if (this.finishedSamples >= this.song.length) {
      subtractInPlace(this.song, this.vocals);
      return { instrumental: this.song, vocals: this.vocals };
    }

    const length = Math.max(1, this.finishedSamples);
    const instrumental = createStereoBuffer(length, this.song.sampleRate);
    const vocals = createStereoBuffer(length, this.song.sampleRate);
    const window = createCrossfadeWindow(length, this.overlapSamples, true, false);
    for (let channel = 0; channel < 2; channel++) {
      vocals.getChannelData(channel).set(this.vocals.getChannelData(channel).subarray(0, length));
      const source = this.song.getChannelData(channel);
      const target = instrumental.getChannelData(channel);
      for (let i = 0; i < length; i++) {
        target[i] = (source[i] ?? 0) * (window[i] ?? 1);
      }
    }
    subtractInPlace(instrumental, vocals);
    return { instrumental, vocals };
  }
}

function subtractInPlace(target: AudioBuffer, amount: AudioBuffer): void {
  for (let channel = 0; channel < 2; channel++) {
    const from = target.getChannelData(channel);
    const minus = amount.getChannelData(channel);
    for (let i = 0; i < from.length; i++) {
      from[i] = (from[i] ?? 0) - (minus[i] ?? 0);
    }
  }
}

function createStereoBuffer(length: number, sampleRate: number): AudioBuffer {
  return new AudioBuffer({ numberOfChannels: 2, length, sampleRate });
}

/**
 * Downmix stereo PCM to mono and downsample to 16 kHz for SwiftF0 & CTC alignment.
 *
 * Applies a lightweight symmetric triangular anti-aliasing filter matched to the
 * decimation ratio before resampling so frequencies above 8 kHz (Nyquist at 16 kHz)
 * do not fold back into the singing pitch / speech formant band.
 */
export function downsampleStereoTo16kMono(
  left: Float32Array,
  right: Float32Array,
  sourceRate: number
): Float32Array {
  const srcLen = Math.min(left.length, right.length);
  if (srcLen === 0 || sourceRate <= 0) {
    return new Float32Array(0);
  }

  const mono = new Float32Array(srcLen);
  for (let i = 0; i < srcLen; i++) {
    mono[i] = 0.5 * ((left[i] ?? 0) + (right[i] ?? 0));
  }

  if (sourceRate === TARGET_ANALYSIS_SR) {
    return mono;
  }

  const ratio = sourceRate / TARGET_ANALYSIS_SR;
  const outLen = Math.max(1, Math.round(srcLen / ratio));
  const out = new Float32Array(outLen);

  // Use triangular window support equal to the decimation ratio (anti-aliasing when ratio > 1)
  const halfSupport = Math.max(1.0, ratio);

  for (let o = 0; o < outLen; o++) {
    const center = (o + 0.5) * ratio - 0.5;
    const start = Math.max(0, Math.ceil(center - halfSupport));
    const end = Math.min(srcLen - 1, Math.floor(center + halfSupport));

    let weightedSum = 0;
    let weightTotal = 0;
    for (let s = start; s <= end; s++) {
      const dist = Math.abs(s - center) / halfSupport;
      const weight = 1.0 - dist;
      if (weight > 0) {
        weightedSum += (mono[s] ?? 0) * weight;
        weightTotal += weight;
      }
    }
    out[o] = weightTotal > 0 ? weightedSum / weightTotal : 0;
  }

  return out;
}
