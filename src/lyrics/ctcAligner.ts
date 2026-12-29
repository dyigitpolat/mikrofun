/**
 * Vocal-activity masking (with p15 bleed-floor adaptation) and exact expanded-state CTC Viterbi forced alignment in pure TypeScript.
 */

import type { LyricLine, LyricWord } from '../types/karaoke';
import { romanizeForCtc } from './romanize';

const SAMPLE_RATE_16K = 16000;
const HOP_MS = 10;
const NEG_INF = -1e30;

/** Output of RMS vocal-activity masking on a 16 kHz mono vocal stem. */
export interface VocalActivityMaskResult {
  readonly mask: Uint8Array;
  readonly rms: Float32Array;
  readonly activeRatio: number;
  readonly frameSec: number;
}

/** Single aligned CTC token span returned by `viterbiCtcAlign`. */
export interface AlignedCtcToken {
  readonly tokenId: number;
  readonly startFrame: number;
  readonly endFrame: number;
  readonly startSec: number;
  readonly endSec: number;
  readonly confidence: number;
}

function percentile(values: Float32Array, q: number): number {
  if (values.length === 0) {
    return 0;
  }
  const sorted = Float32Array.from(values).sort();
  const idx = (sorted.length - 1) * Math.max(0, Math.min(1, q / 100));
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  const vLo = sorted[lo] ?? 0;
  const vHi = sorted[hi] ?? vLo;
  return lo === hi ? vLo : vLo * (hi - idx) + vHi * (idx - lo);
}

/**
 * Compute an O(N) sliding-window RMS envelope and binary vocal-activity mask on 16 kHz mono PCM.
 *
 * Includes **p15 bleed-floor adaptation**: on clean separated stems, `p15` sits near zero so the
 * standard `-26 dB below p95` threshold captures soft breaths and singing. On moderate-bleed stems
 * (e.g. `~-9 dB` backing bleed or Mid/Side DSP), `p15` rises above `relThresh`, so the threshold
 * adapts to `min(0.65 * p95, p15 + 0.30 * (p95 - p15))` to prevent VAD collapse (`activeRatio = 1.0`).
 */
export function computeVocalActivityMask(
  mono16k: Float32Array,
  frameMs = 20,
): VocalActivityMaskResult {
  const frameSec = HOP_MS / 1000;
  const n = mono16k.length;
  if (n === 0) {
    return {
      mask: new Uint8Array(0),
      rms: new Float32Array(0),
      activeRatio: 0,
      frameSec,
    };
  }

  const frameLen = Math.max(1, Math.round((SAMPLE_RATE_16K * frameMs) / 1000));
  const hopLen = Math.max(1, Math.round((SAMPLE_RATE_16K * HOP_MS) / 1000));
  const nFrames = Math.max(1, 1 + Math.floor(Math.max(0, n - frameLen) / hopLen));

  // Prefix sum of squared samples computes exact sliding RMS in O(N).
  const prefix = new Float64Array(n + 1);
  let acc = 0;
  for (let i = 0; i < n; i++) {
    const x = mono16k[i] ?? 0;
    acc += x * x;
    prefix[i + 1] = acc;
  }

  const rms = new Float32Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    const start = f * hopLen;
    const end = Math.min(n, start + frameLen);
    const count = Math.max(1, end - start);
    const sumSq = (prefix[end] ?? 0) - (prefix[start] ?? 0);
    rms[f] = Math.sqrt(Math.max(0, sumSq / count));
  }

  const p95 = percentile(rms, 95);
  const p15 = percentile(rms, 15);
  const relThresh = p95 * Math.pow(10, -26 / 20);
  let threshold = Math.max(0.005, relThresh);

  if (p15 > relThresh && p95 > p15 * 1.35) {
    const bleedThresh = Math.min(0.65 * p95, p15 + 0.3 * (p95 - p15));
    threshold = Math.max(threshold, bleedThresh);
  }

  const mask = new Uint8Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    mask[f] = (rms[f] ?? 0) >= threshold ? 1 : 0;
  }

  // Hangover bridging (120 ms) prevents brief unvoiced consonants from chopping phrases.
  const hangFrames = Math.round(120 / HOP_MS);
  let i = 0;
  while (i < nFrames) {
    if (mask[i] === 1) {
      i++;
      continue;
    }
    let j = i;
    while (j < nFrames && mask[j] === 0) {
      j++;
    }
    if (i > 0 && j < nFrames && j - i <= hangFrames) {
      for (let k = i; k < j; k++) {
        mask[k] = 1;
      }
    }
    i = j;
  }

  // Drop isolated noise blips shorter than 80 ms.
  const minActiveFrames = Math.max(1, Math.round(80 / HOP_MS));
  let activeCount = 0;
  i = 0;
  while (i < nFrames) {
    if (mask[i] === 0) {
      i++;
      continue;
    }
    let j = i;
    while (j < nFrames && mask[j] === 1) {
      j++;
    }
    if (j - i < minActiveFrames) {
      for (let k = i; k < j; k++) {
        mask[k] = 0;
      }
    } else {
      activeCount += j - i;
    }
    i = j;
  }

  return {
    mask,
    rms,
    activeRatio: Math.round((activeCount / nFrames) * 10000) / 10000,
    frameSec,
  };
}

/**
 * Exact expanded-state CTC Viterbi forced alignment decoder (Graves 2006 / torchaudio MMS_FA).
 *
 * State expansion `S` of length `2L + 1`:
 * - Even states `S[2k] = blankId` (optional silence / separator)
 * - Odd states `S[2k + 1] = targetTokens[k]`
 *
 * CTC blank-skip rule: transition `s - 2 -> s` is permitted **only** when `s` is odd (non-blank)
 * AND `S[s] !== S[s - 2]`. Two identical consecutive tokens (e.g. `"l", "l"` in `"hello"`, or
 * `"n", "n"` in German `"könnte"`) MUST pass through the blank state between them.
 */
export function viterbiCtcAlign(
  logProbs: readonly Float32Array[],
  targetTokens: readonly number[],
  blankId: number,
  frameDurationSec: number,
): AlignedCtcToken[] {
  const nFrames = logProbs.length;
  const L = targetTokens.length;
  if (nFrames === 0 || L === 0) {
    return [];
  }

  // Verify minimum frames required accounting for mandatory blanks between repeated tokens.
  let minFrames = L;
  for (let k = 1; k < L; k++) {
    if (targetTokens[k] === targetTokens[k - 1]) {
      minFrames++;
    }
  }
  if (nFrames < minFrames) {
    throw new RangeError(
      `Audio too short (${nFrames} frames) for ${L} CTC tokens (minimum required: ${minFrames}).`,
    );
  }

  const nStates = 2 * L + 1;
  const states = new Int32Array(nStates);
  for (let s = 0; s < nStates; s++) {
    states[s] = s % 2 === 0 ? blankId : (targetTokens[s >> 1] ?? blankId);
  }

  // Flat Uint8Array backpointer table storing relative state delta (0, 1, or 2) uses 4x less RAM than Int32Array.
  const backptr = new Uint8Array(nFrames * nStates);
  let prev = new Float64Array(nStates).fill(NEG_INF);
  let curr = new Float64Array(nStates);

  const row0 = logProbs[0];
  if (!row0) {
    return [];
  }
  prev[0] = row0[states[0] ?? blankId] ?? NEG_INF;
  prev[1] = row0[states[1] ?? blankId] ?? NEG_INF;

  for (let t = 1; t < nFrames; t++) {
    const row = logProbs[t];
    if (!row) {
      continue;
    }
    curr.fill(NEG_INF);
    const bpOffset = t * nStates;

    for (let s = 0; s < nStates; s++) {
      let bestScore = prev[s] ?? NEG_INF;
      let bestDelta = 0;

      if (s >= 1) {
        const scoreAdv = prev[s - 1] ?? NEG_INF;
        if (scoreAdv > bestScore) {
          bestScore = scoreAdv;
          bestDelta = 1;
        }
      }

      if (s >= 2 && (s & 1) === 1 && states[s] !== states[s - 2]) {
        const scoreSkip = prev[s - 2] ?? NEG_INF;
        if (scoreSkip > bestScore) {
          bestScore = scoreSkip;
          bestDelta = 2;
        }
      }

      if (bestScore > NEG_INF / 2) {
        const emit = row[states[s] ?? blankId] ?? NEG_INF;
        curr[s] = bestScore + emit;
        backptr[bpOffset + s] = bestDelta;
      }
    }

    const tmp = prev;
    prev = curr;
    curr = tmp;
  }

  const lastBlankScore = prev[nStates - 1] ?? NEG_INF;
  const lastTokScore = prev[nStates - 2] ?? NEG_INF;
  let state = lastBlankScore >= lastTokScore ? nStates - 1 : nStates - 2;
  if ((prev[state] ?? NEG_INF) <= NEG_INF / 2) {
    throw new Error('CTC Viterbi failed to find a valid alignment path.');
  }

  const path = new Int32Array(nFrames);
  for (let t = nFrames - 1; t >= 0; t--) {
    path[t] = state;
    state -= backptr[t * nStates + state] ?? 0;
  }

  // Group frame spans per target token index k (odd state 2k + 1).
  const firstFrame = new Int32Array(L).fill(-1);
  const lastFrame = new Int32Array(L).fill(-1);
  const lpSum = new Float64Array(L);
  const lpCount = new Int32Array(L);

  for (let t = 0; t < nFrames; t++) {
    const st = path[t] ?? 0;
    if ((st & 1) === 1) {
      const k = st >> 1;
      if (firstFrame[k] === -1) {
        firstFrame[k] = t;
      }
      lastFrame[k] = t;
      const tokId = targetTokens[k] ?? blankId;
      lpSum[k] = (lpSum[k] ?? 0) + (logProbs[t]?.[tokId] ?? NEG_INF);
      lpCount[k] = (lpCount[k] ?? 0) + 1;
    }
  }

  const results: AlignedCtcToken[] = [];
  for (let k = 0; k < L; k++) {
    const fStart = firstFrame[k] ?? -1;
    const fEnd = (lastFrame[k] ?? -1) + 1;
    const count = lpCount[k] ?? 0;
    if (fStart < 0 || count === 0) {
      continue;
    }
    const meanLp = (lpSum[k] ?? 0) / count;
    const confidence = Math.max(0, Math.min(1, Math.exp(meanLp)));
    results.push({
      tokenId: targetTokens[k] ?? blankId,
      startFrame: fStart,
      endFrame: fEnd,
      startSec: Math.round(fStart * frameDurationSec * 10000) / 10000,
      endSec: Math.round(fEnd * frameDurationSec * 10000) / 10000,
      confidence: Math.round(confidence * 10000) / 10000,
    });
  }
  return results;
}

/**
 * Exact 29-token `torchaudio.pipelines.MMS_FA` vocabulary used by `xycld/lyric-align-mms-fa`
 * (`mms_fa_uint8.onnx`). Token `0` (`"-"`) is CTC blank; token `28` (`"*"`) is the constant
 * `0.0` star wildcard appended after the 28-class `log_softmax` (`0..27`).
 */
export const MMS_FA_VOCAB: Readonly<Record<string, number>> = {
  '-': 0,
  a: 1,
  i: 2,
  e: 3,
  n: 4,
  o: 5,
  u: 6,
  t: 7,
  s: 8,
  r: 9,
  m: 10,
  k: 11,
  l: 12,
  d: 13,
  g: 14,
  h: 15,
  y: 16,
  b: 17,
  p: 18,
  w: 19,
  c: 20,
  v: 21,
  j: 22,
  z: 23,
  f: 24,
  "'": 25,
  q: 26,
  x: 27,
  '*': 28,
};

export const MMS_FA_BLANK_ID = 0;
export const MMS_FA_STAR_ID = 28;
export const MMS_FA_EMISSION_VOCAB_SIZE = 28;

/** Planned audio slice for memory-safe chunked CTC ONNX inference. */
export interface CtcChunkSlice {
  readonly index: number;
  readonly startSample: number;
  readonly endSample: number;
  readonly trimLeftSec: number;
  readonly trimRightSec: number;
}

/** Raw per-chunk output tensor slice ready for overlap-trimmed stitching. */
export interface CtcChunkEmission {
  readonly data: Float32Array;
  readonly numFrames: number;
  readonly vocabSize: number;
  readonly chunkDurationSec: number;
  readonly trimLeftSec: number;
  readonly trimRightSec: number;
}

/** Pre-tokenized word belonging to a lyric line, optionally carrying pre-romanized text (e.g. Japanese Kanji). */
export interface PreparedCtcWord {
  readonly displayWord: string;
  readonly romanized?: string;
}

/** Pre-tokenized lyric line ready for full-song CTC forced alignment. */
export interface PreparedCtcLine {
  readonly text: string;
  readonly words: readonly PreparedCtcWord[];
}

/**
 * Partition a 16 kHz mono vocal stem into `~chunkSec` (default `28 s`) overlapping windows
 * (`overlapSec = 2.0 s`, trimming `1.0 s` from interior boundaries) while absorbing short
 * trailing tails (`<= overlapSec`) into the final chunk to avoid tiny sliver windows.
 */
export function planAudioChunks(
  totalSamples: number,
  sampleRate = SAMPLE_RATE_16K,
  chunkSec = 28.0,
  overlapSec = 2.0,
): CtcChunkSlice[] {
  if (totalSamples <= 0 || sampleRate <= 0) {
    return [];
  }
  const chunkSamples = Math.max(sampleRate, Math.round(chunkSec * sampleRate));
  const overlapSamples = Math.max(0, Math.min(Math.floor(chunkSamples / 4), Math.round(overlapSec * sampleRate)));
  const hopSamples = Math.max(1, chunkSamples - overlapSamples);
  const trimHalfSec = overlapSamples / (2 * sampleRate);

  if (totalSamples <= chunkSamples + overlapSamples) {
    return [
      {
        index: 0,
        startSample: 0,
        endSample: totalSamples,
        trimLeftSec: 0,
        trimRightSec: 0,
      },
    ];
  }

  const slices: CtcChunkSlice[] = [];
  let start = 0;
  let idx = 0;
  while (start < totalSamples) {
    const remaining = totalSamples - start;
    const isLast = remaining <= chunkSamples + overlapSamples;
    const end = isLast ? totalSamples : Math.min(totalSamples, start + chunkSamples);
    slices.push({
      index: idx,
      startSample: start,
      endSample: end,
      trimLeftSec: idx === 0 ? 0 : trimHalfSec,
      trimRightSec: isLast ? 0 : trimHalfSec,
    });
    if (isLast) {
      break;
    }
    start += hopSamples;
    idx++;
  }
  return slices;
}

function logSoftmaxRowInto(
  src: Float32Array,
  srcOffset: number,
  len: number,
  dst: Float32Array,
): void {
  let maxVal = -Infinity;
  for (let v = 0; v < len; v++) {
    const x = src[srcOffset + v] ?? -Infinity;
    if (x > maxVal) maxVal = x;
  }
  let sumExp = 0;
  for (let v = 0; v < len; v++) {
    sumExp += Math.exp((src[srcOffset + v] ?? -Infinity) - maxVal);
  }
  const logZ = maxVal + Math.log(Math.max(1e-30, sumExp));
  for (let v = 0; v < len; v++) {
    dst[v] = (src[srcOffset + v] ?? -Infinity) - logZ;
  }
}

function isRowAlreadyLogProbabilities(src: Float32Array, srcOffset: number, len: number): boolean {
  let sumExp = 0;
  for (let v = 0; v < len; v++) {
    const x = src[srcOffset + v] ?? -Infinity;
    if (x > 1e-3) {
      return false;
    }
    sumExp += Math.exp(x);
  }
  return Math.abs(sumExp - 1.0) <= 0.05;
}

/**
 * Stitch overlap-trimmed chunk emission tensors into a contiguous frame-major `[T, outVocab]`
 * log-probability matrix. Automatically detects whether outputs are already `log_softmax`
 * probabilities (like `mms_fa_uint8.onnx` over `0..27`) or raw logits needing `log_softmax`.
 */
export function stitchChunkLogProbs(
  chunks: readonly CtcChunkEmission[],
  totalDurationSec: number,
  outVocabSize = MMS_FA_EMISSION_VOCAB_SIZE,
): { readonly frames: Float32Array[]; readonly frameDurationSec: number } {
  const frames: Float32Array[] = [];

  for (const chunk of chunks) {
    if (chunk.numFrames <= 0 || chunk.vocabSize <= 0) {
      continue;
    }
    const effectiveVocab = Math.min(outVocabSize, chunk.vocabSize);
    const frameDur = chunk.chunkDurationSec / Math.max(1, chunk.numFrames);
    const trimLeft = Math.max(0, Math.round(chunk.trimLeftSec / frameDur));
    const trimRight = Math.max(0, Math.round(chunk.trimRightSec / frameDur));
    const fStart = Math.min(chunk.numFrames, trimLeft);
    const fEnd = Math.max(fStart, chunk.numFrames - trimRight);
    if (fEnd <= fStart) {
      continue;
    }

    const sampleFrame = Math.min(fEnd - 1, Math.floor((fStart + fEnd) / 2));
    const alreadyLogProbs = isRowAlreadyLogProbabilities(
      chunk.data,
      sampleFrame * chunk.vocabSize,
      effectiveVocab,
    );

    for (let f = fStart; f < fEnd; f++) {
      const srcOffset = f * chunk.vocabSize;
      const row = new Float32Array(effectiveVocab);
      if (alreadyLogProbs) {
        for (let v = 0; v < effectiveVocab; v++) {
          row[v] = chunk.data[srcOffset + v] ?? NEG_INF;
        }
      } else {
        logSoftmaxRowInto(chunk.data, srcOffset, effectiveVocab, row);
      }
      frames.push(row);
    }
  }

  const frameDurationSec =
    frames.length > 0 && totalDurationSec > 0 ? totalDurationSec / frames.length : 0.02;
  return { frames, frameDurationSec };
}

function roundSec4(sec: number): number {
  return Math.round(sec * 10000) / 10000;
}

function hasNonLatinLetters(text: string): boolean {
  return /[\u0370-\u03ff\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3]/.test(text);
}

/**
 * Convenience helper aligning multilingual display words (`words`) against a CTC emission matrix
 * using `romanizeForCtc` + `viterbiCtcAlign`, returning karaoke-ready `LyricWord[]`.
 */
export function alignWordsWithCtc(
  logProbs: readonly Float32Array[],
  words: readonly string[],
  vocab: Readonly<Record<string, number>>,
  frameDurationSec: number,
  blankId = 0,
  wordDelimiter?: string,
  timeOffsetSec = 0,
): LyricWord[] {
  const delimId = wordDelimiter !== undefined ? vocab[wordDelimiter] : undefined;
  const tokens: number[] = [];
  const wordSpans: Array<{ word: string; romanized: string; startIdx: number; endIdx: number }> =
    [];

  for (const displayWord of words) {
    const rom = romanizeForCtc(displayWord);
    const chars = Array.from(rom).filter((ch) => {
      if (ch === '*') return false;
      const id = vocab[ch];
      return id !== undefined && id !== blankId;
    });
    if (chars.length === 0) {
      continue;
    }
    if (tokens.length > 0 && delimId !== undefined) {
      tokens.push(delimId);
    }
    const startIdx = tokens.length;
    for (const ch of chars) {
      const id = vocab[ch];
      if (id !== undefined) {
        tokens.push(id);
      }
    }
    wordSpans.push({ word: displayWord, romanized: rom, startIdx, endIdx: tokens.length });
  }

  if (tokens.length === 0) {
    return [];
  }

  const alignedTokens = viterbiCtcAlign(logProbs, tokens, blankId, frameDurationSec);
  const alignedWords: LyricWord[] = [];

  for (const span of wordSpans) {
    const slice = alignedTokens.slice(span.startIdx, span.endIdx);
    const first = slice[0];
    const last = slice[slice.length - 1];
    if (!first || !last) {
      continue;
    }
    const avgConf = slice.reduce((sum, tok) => sum + tok.confidence, 0) / slice.length;
    alignedWords.push({
      word: span.word,
      start: roundSec4(timeOffsetSec + first.startSec),
      end: roundSec4(timeOffsetSec + last.endSec),
      confidence: roundSec4(avgConf),
      ...(span.romanized !== span.word.toLowerCase() ? { romanized: span.romanized } : {}),
    });
  }
  return alignedWords;
}

/**
 * Align line-grouped multilingual words against a full-song CTC emission matrix, preserving
 * line structure, pre-romanized Japanese Kanji / Hangul liaison readings, and monotonic
 * non-overlapping karaoke timestamps clamped to `[0, durationSec]`.
 */
export function alignPreparedLinesWithCtc(
  logProbs: readonly Float32Array[],
  preparedLines: readonly PreparedCtcLine[],
  vocab: Readonly<Record<string, number>> = MMS_FA_VOCAB,
  frameDurationSec = 0.02,
  blankId = MMS_FA_BLANK_ID,
  durationSec?: number,
): LyricLine[] {
  if (logProbs.length === 0 || preparedLines.length === 0) {
    return [];
  }

  const maxDur =
    durationSec !== undefined && Number.isFinite(durationSec) && durationSec > 0
      ? durationSec
      : logProbs.length * frameDurationSec;

  const tokens: number[] = [];
  interface SpanEntry {
    readonly lineIndex: number;
    readonly displayWord: string;
    readonly explicitRomanized?: string;
    readonly computedRom: string;
    readonly startIdx: number;
    readonly endIdx: number;
  }
  const spans: SpanEntry[] = [];

  for (let li = 0; li < preparedLines.length; li++) {
    const line = preparedLines[li];
    if (!line) continue;
    for (const w of line.words) {
      const rom = w.romanized !== undefined ? romanizeForCtc(w.romanized) : romanizeForCtc(w.displayWord);
      const chars = Array.from(rom).filter((ch) => {
        if (ch === '*') return false;
        const id = vocab[ch];
        return id !== undefined && id !== blankId;
      });
      if (chars.length === 0) {
        continue;
      }
      const startIdx = tokens.length;
      for (const ch of chars) {
        const id = vocab[ch];
        if (id !== undefined) {
          tokens.push(id);
        }
      }
      spans.push({
        lineIndex: li,
        displayWord: w.displayWord,
        ...(w.romanized !== undefined ? { explicitRomanized: w.romanized } : {}),
        computedRom: rom,
        startIdx,
        endIdx: tokens.length,
      });
    }
  }

  if (tokens.length === 0) {
    return [];
  }

  const alignedTokens = viterbiCtcAlign(logProbs, tokens, blankId, frameDurationSec);
  const wordsByLine = new Map<number, LyricWord[]>();
  let prevEnd = 0;

  for (const span of spans) {
    const slice = alignedTokens.slice(span.startIdx, span.endIdx);
    const first = slice[0];
    const last = slice[slice.length - 1];
    if (!first || !last) {
      continue;
    }
    const avgConf = slice.reduce((sum, tok) => sum + tok.confidence, 0) / slice.length;
    const rawStart = Math.max(prevEnd, Math.min(maxDur, first.startSec));
    const rawEnd = Math.max(rawStart + 0.04, Math.min(maxDur, last.endSec));
    const clampedEnd = Math.max(rawStart, Math.min(maxDur, rawEnd));
    prevEnd = clampedEnd;

    const romanized =
      span.explicitRomanized ??
      (hasNonLatinLetters(span.displayWord) && span.computedRom ? span.computedRom : undefined);

    const bucket = wordsByLine.get(span.lineIndex) ?? [];
    bucket.push({
      word: span.displayWord,
      start: roundSec4(rawStart),
      end: roundSec4(clampedEnd),
      confidence: roundSec4(avgConf),
      ...(romanized ? { romanized } : {}),
    });
    wordsByLine.set(span.lineIndex, bucket);
  }

  const result: LyricLine[] = [];
  for (let li = 0; li < preparedLines.length; li++) {
    const prep = preparedLines[li];
    const lineWords = wordsByLine.get(li);
    if (!prep || !lineWords || lineWords.length === 0) {
      continue;
    }
    const firstWord = lineWords[0];
    const lastWord = lineWords[lineWords.length - 1];
    if (!firstWord || !lastWord) {
      continue;
    }
    result.push({
      start: firstWord.start,
      end: lastWord.end,
      text: prep.text,
      words: lineWords,
    });
  }

  return result;
}
