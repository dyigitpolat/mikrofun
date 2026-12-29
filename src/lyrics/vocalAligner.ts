/**
 * Fits timed lyrics to the vocals actually extracted from a recording.
 *
 * Lyrics are usually timed for one particular release. The user's recording may start later, run
 * at a slightly different tempo, drift like a live performance does, or have a longer break or a
 * missing section. The words and their order are right, so only the clock has to be bent:
 *
 *  1. **Whole song:** search tempo and start offset for the best match between where the lyrics
 *     expect singing and pauses, and where the vocal track has them.
 *  2. **Line by line:** a Viterbi search moves every line onto a phrase start in the vocals. Small
 *     drift between neighbouring lines is cheap; a jump (longer break, cut section) costs a fixed
 *     amount, less inside a pause.
 *
 * Pure signal processing on the 16 kHz vocal stem: no model, a fraction of a second per song.
 */

import type { LyricLine, LyricsTrack, LyricWord } from '../types/karaoke';
import { estimateWordWeight } from './lrcParser';

const SAMPLE_RATE = 16000;
const HOP_SEC = 0.02;
const FFT_SIZE = 512;
/** Spectral level nothing audible stays below, so that silence never counts as singing. */
const MIN_SINGING_DB = -10;

/** How far tempo may differ from the release the lyrics were timed for. */
const MAX_TEMPO_CHANGE = 0.12;
const TEMPO_STEP = 0.004;
const MAX_OFFSET_SEC = 60;
const OFFSET_STEP_SEC = 0.1;
const MIN_GUESS_RATING = 0.05;
const MAX_GUESSES = 5;

const LINE_STEP_SEC = 0.04;
/** Room for a long section to be missing or added, as in TV edits of album tracks. */
const LINE_REACH_SEC = 40;
/** Neighbouring lines may drift apart smoothly by up to this much; beyond it is a jump. */
const DRIFT_REACH_SEC = 1.6;
/** Lines in a row that a recording may leave out, and the evidence it takes to believe so. */
const MAX_SKIPPED_LINES = 14;
const SKIP_COST = 0.8;
const SKIP_MORE_COST = 0.25;
/** How much the pauses around a line count as evidence for where it belongs. */
const REST_WEIGHT = 1.7;
const OUTSIDE_COST = -6;
const MIN_LINE_GAP_SEC = 0.25;
const MIN_SUNG_SHARE = 0.7;

/** What the vocals are doing over time, at `HOP_SEC` resolution. */
export interface VocalFeatures {
  /** 0 = silent, 1 = singing. */
  readonly activity: Float32Array;
  /** Strength of a sung onset, 0..1. */
  readonly onsets: Float32Array;
  readonly durationSec: number;
}

export interface LyricsAlignment {
  /** New start time of every line in seconds, or `null` if this recording leaves the line out. */
  readonly starts: readonly (number | null)[];
  /** Tempo of the recording relative to the lyrics (`1.03`: the recording runs 3% slower). */
  readonly stretch: number;
  readonly offsetSec: number;
  /** How well the vocals fit, before and after, roughly -1..1. */
  readonly fitBefore: number;
  readonly fitAfter: number;
}

interface TimedLine {
  readonly start: number;
  /** Estimated time actually spent singing the line. */
  readonly sung: number;
  /** Silence expected after the line, and before it. */
  readonly rest: number;
  readonly restBefore: number;
}

export function analyzeVocals(mono16k: Float32Array): VocalFeatures {
  const hop = Math.round(HOP_SEC * SAMPLE_RATE);
  const frames = Math.max(0, Math.floor((mono16k.length - FFT_SIZE) / hop) + 1);
  const level = new Float32Array(frames);
  const flux = new Float32Array(frames);
  const re = new Float32Array(FFT_SIZE);
  const im = new Float32Array(FFT_SIZE);
  let previous = new Float32Array(BAND_EDGES.length - 1);

  for (let f = 0; f < frames; f++) {
    for (let i = 0; i < FFT_SIZE; i++) {
      re[i] = (mono16k[f * hop + i] ?? 0) * (WINDOW[i] ?? 0);
      im[i] = 0;
    }
    fft(re, im);
    const bands = new Float32Array(BAND_EDGES.length - 1);
    let total = 0;
    let rise = 0;
    for (let b = 0; b < bands.length; b++) {
      let power = 0;
      for (let k = BAND_EDGES[b] ?? 0; k < (BAND_EDGES[b + 1] ?? 0); k++) {
        power += (re[k] ?? 0) ** 2 + (im[k] ?? 0) ** 2;
      }
      total += power;
      bands[b] = Math.log10(power + 1e-4);
      rise += Math.max(0, (bands[b] ?? 0) - (previous[b] ?? 0));
    }
    level[f] = 10 * Math.log10(total + 1e-6);
    flux[f] = rise / bands.length;
    previous = bands;
  }

  const loud = percentile(level, 0.95);
  const quiet = percentile(level, 0.1);
  // Separation leaves some backing in the pauses; put the threshold above it but well below singing.
  const threshold = Math.max(MIN_SINGING_DB, loud - 28, Math.min(loud - 12, quiet + 0.35 * (loud - quiet)));
  const activity = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    activity[f] = 1 / (1 + Math.exp(-((level[f] ?? 0) - threshold) / 2));
  }

  const strongFlux = percentile(flux, 0.98) || 1;
  const onsets = new Float32Array(frames);
  const lookBack = Math.round(0.3 / HOP_SEC);
  const lookAhead = Math.round(0.24 / HOP_SEC);
  const sums = prefixSum(activity);
  for (let f = 0; f < frames; f++) {
    // A phrase starts where singing follows a pause; spectral change alone marks its syllables.
    const before = meanOf(sums, f - lookBack, f);
    const after = meanOf(sums, f, f + lookAhead);
    const phrase = Math.max(0, after - before);
    const syllable = Math.min(1, (flux[f] ?? 0) / strongFlux);
    onsets[f] = Math.min(1, 0.75 * phrase + 0.35 * syllable * after);
  }
  return { activity, onsets: spread(onsets), durationSec: mono16k.length / SAMPLE_RATE };
}

/** Work out when each line is sung in this recording, or `null` if there is too little to go on. */
export function alignLinesToVocals(
  lines: readonly LyricLine[],
  vocals: VocalFeatures,
): LyricsAlignment | null {
  const timed = estimateSinging(lines);
  if (timed.length < 4 || vocals.durationSec < 20) {
    return null;
  }
  const activity = prefixSum(vocals.activity);
  // Only the start of a song may have been prepared; then lines after its end are nothing unusual.
  const isPartial = (timed[timed.length - 1]?.start ?? 0) > vocals.durationSec + 10;
  const fitOf = (starts: readonly (number | null)[], stretch: number): number => {
    const within = starts.map((start) => (start !== null && start > vocals.durationSec ? null : start));
    return fit(timed, within, stretch, activity, vocals, 0);
  };

  const original = timed.map((line) => line.start);
  // A song that drifts has no single right tempo, so refine several plausible ones and compare.
  const attempts = findTempoAndOffset(timed, activity, vocals, isPartial).map((guess) => ({
    ...guess,
    ...refineLines(timed, guess, activity, vocals, isPartial),
  }));
  const winner = attempts.reduce<(typeof attempts)[number] | null>(
    (best, attempt) => (!best || attempt.score > best.score ? attempt : best),
    null,
  );
  if (!winner) return null;
  const { stretch, offsetSec, starts } = winner;
  return {
    starts,
    stretch,
    offsetSec,
    fitBefore: fitOf(original, 1),
    fitAfter: fitOf(starts, stretch),
  };
}

/** Lines often carry no end time, so estimate how long each is sung from its amount of text. */
function estimateSinging(lines: readonly LyricLine[]): TimedLine[] {
  const weights = lines.map((line) => Math.max(1, countSyllables(line.text)));
  const pace: number[] = [];
  lines.forEach((line, i) => {
    const next = lines[i + 1];
    if (next && next.start - line.start < 12) pace.push((next.start - line.start) / (weights[i] ?? 1));
  });
  // Lines sung back to back show the pace; slower ones include a pause.
  const secPerSyllable = percentileOf(pace, 0.35) || 0.25;
  let restBefore = 0;
  return lines.map((line, i) => {
    const next = lines[i + 1];
    const lastWord = line.words.length > 1 ? line.words[line.words.length - 1] : undefined;
    // Some lyrics mark where a line stops before a break; then `end` comes before the next start.
    const available = next ? Math.max(0.3, next.start - line.start) : 6;
    const marked = line.end > line.start ? line.end - line.start : available;
    const byText = (weights[i] ?? 1) * secPerSyllable * 1.15;
    const byWords = lastWord && lastWord.end > line.start ? lastWord.end - line.start : byText;
    const sung = Math.max(0.3, Math.min(available, marked, byText, Math.max(0.3, byWords)));
    const rest = Math.max(0, available - sung);
    const timed = { start: line.start, sung, rest, restBefore };
    restBefore = rest;
    return timed;
  });
}

function countSyllables(text: string): number {
  const cjk = text.match(/[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3]/g)?.length ?? 0;
  const vowels = text.normalize('NFD').match(/[aeiouyıæœøаеёиоуыэюяіїєαεηιουω]+/giu)?.length ?? 0;
  return cjk + vowels;
}

/**
 * Match between expected and actual singing: 1 = sings where lyrics are and rests where they rest.
 * `beyondEnd` is what a line placed after the end of the recording costs.
 */
function fit(
  lines: readonly TimedLine[],
  starts: readonly (number | null)[],
  stretch: number,
  activity: Float64Array,
  vocals: VocalFeatures,
  beyondEnd: number,
): number {
  let score = 0;
  let weight = 0;
  lines.forEach((line, i) => {
    const start = starts[i] ?? null;
    if (start === null) return;
    const { sung, rest } = line;
    if (start > vocals.durationSec) {
      score -= beyondEnd * sung;
      weight += sung + 1.0;
      return;
    }
    const inside = meanOf(activity, toFrame(start), toFrame(start + sung * stretch));
    score += (2 * inside - 1) * sung + onsetAt(vocals, start) * 1.0;
    weight += sung + 1.0;
    const next = starts[i + 1] ?? undefined;
    const restSec = Math.min(6, next === undefined ? 0 : Math.max(0, next - start - sung * stretch));
    if (rest > 0.8 && restSec > 0.4) {
      const from = start + sung * stretch;
      const outside = meanOf(activity, toFrame(from + 0.15), toFrame(from + restSec - 0.1));
      score += (1 - 2 * outside) * restSec * 0.6;
      weight += restSec * 0.6;
    }
  });
  return weight > 0 ? score / weight : 0;
}

interface TempoGuess {
  readonly stretch: number;
  readonly offsetSec: number;
}

/** Most promising combinations of tempo and start offset for the song as a whole, best first. */
function findTempoAndOffset(
  lines: readonly TimedLine[],
  activity: Float64Array,
  vocals: VocalFeatures,
  isPartial: boolean,
): readonly TempoGuess[] {
  const first = lines[0]?.start ?? 0;
  const last = lines[lines.length - 1]?.start ?? 0;
  const starts = new Array<number>(lines.length);
  const rate = (stretch: number, offsetSec: number): number => {
    // Nearly everything has to be sung within the recording, unless that stops early.
    const isPastEnd = last * stretch + offsetSec > vocals.durationSec + 10;
    if (first * stretch + offsetSec < -2 || (isPastEnd && !isPartial)) {
      return Number.NEGATIVE_INFINITY;
    }
    lines.forEach((line, i) => {
      starts[i] = line.start * stretch + offsetSec;
    });
    // Prefer leaving the timing alone when the evidence is equal.
    return (
      fit(lines, starts, stretch, activity, vocals, isPartial ? 0 : 1) -
      0.6 * Math.abs(stretch - 1) -
      0.0006 * Math.abs(offsetSec)
    );
  };

  const guesses: (TempoGuess & { rating: number })[] = [];
  const steps = Math.round(MAX_TEMPO_CHANGE / TEMPO_STEP);
  for (let s = -steps; s <= steps; s++) {
    const stretch = 1 + s * TEMPO_STEP;
    for (let offsetSec = -MAX_OFFSET_SEC; offsetSec <= MAX_OFFSET_SEC; offsetSec += OFFSET_STEP_SEC) {
      const rating = rate(stretch, offsetSec);
      if (rating > MIN_GUESS_RATING) guesses.push({ stretch, offsetSec, rating });
    }
  }
  guesses.sort((a, b) => b.rating - a.rating);

  const middle = (first + last) / 2;
  const chosen: TempoGuess[] = [{ stretch: 1, offsetSec: 0 }];
  for (const guess of guesses) {
    if (chosen.length > MAX_GUESSES) break;
    // Guesses that put the middle of the song at about the same time lead to the same result.
    const isNew = chosen.every(
      (other) =>
        Math.abs(middle * (guess.stretch - other.stretch) + guess.offsetSec - other.offsetSec) > 1.5 ||
        Math.abs(guess.stretch - other.stretch) > 0.03,
    );
    if (isNew) chosen.push(guess);
  }
  return chosen;
}

/** A missing section is one event, however many lines it takes with it. */
function skipCost(count: number): number {
  return count === 0 ? 0 : SKIP_COST + SKIP_MORE_COST * (count - 1);
}

/** One way of reaching a line in the Viterbi search: which earlier line was sung last, and when. */
interface Arrival {
  readonly fromLine: Int16Array;
  readonly fromState: Int16Array;
}

/**
 * Find each line's start near its expected time, or `null` for lines this recording leaves out.
 * States are shifts from the expected time in steps of `LINE_STEP_SEC`.
 */
function refineLines(
  lines: readonly TimedLine[],
  { stretch, offsetSec }: TempoGuess,
  activity: Float64Array,
  vocals: VocalFeatures,
  isPartial: boolean,
): { readonly starts: readonly (number | null)[]; readonly score: number } {
  const reach = Math.round(LINE_REACH_SEC / LINE_STEP_SEC);
  const states = 2 * reach + 1;
  const driftReach = Math.round(DRIFT_REACH_SEC / LINE_STEP_SEC);
  const shiftOf = (state: number): number => (state - reach) * LINE_STEP_SEC;
  const expected = lines.map((line) => line.start * stretch + offsetSec);

  const scores: Float64Array[] = [];
  /** For each line, the best score at any shift up to and including each state, and where it was. */
  const bestUpTo: { readonly score: Float64Array; readonly state: Int16Array }[] = [];
  const arrivals: Arrival[] = [];

  lines.forEach((line, i) => {
    const base = expected[i] ?? 0;
    const score = new Float64Array(states).fill(Number.NEGATIVE_INFINITY);
    const fromLine = new Int16Array(states).fill(-1);
    const fromState = new Int16Array(states);

    if (i <= MAX_SKIPPED_LINES) {
      for (let state = 0; state < states; state++) {
        score[state] = -0.05 * Math.abs(shiftOf(state)) - skipCost(i);
      }
    }
    for (let before = Math.max(0, i - 1 - MAX_SKIPPED_LINES); before < i; before++) {
      const skipped = i - 1 - before;
      const gap = base - (expected[before] ?? 0);
      // The next line cannot start before this one has mostly been sung.
      const needed = Math.max(MIN_LINE_GAP_SEC, MIN_SUNG_SHARE * (lines[before]?.sung ?? 0) * stretch);
      const maxBackward = Math.floor((gap - needed) / LINE_STEP_SEC);
      // Edits are made in pauses, at either end of what was cut.
      const pause = Math.max(lines[before]?.rest ?? 0, line.restBefore) * stretch;
      const jumpCost = (pause > 2 ? 2.1 : pause > 0.8 ? 3.1 : 4.5) + skipCost(skipped);
      const reached = bestUpTo[before];
      const previous = scores[before];
      if (!reached || !previous) continue;
      // Timing wanders between lines in proportion to the time between them.
      const driftCost = 0.9 / Math.max(0.25, Math.min(1.2, 0.12 * gap));

      for (let state = 0; state < states; state++) {
        const highest = Math.min(states - 1, state + maxBackward);
        if (highest < 0) continue;
        let best = (reached.score[highest] ?? 0) - jumpCost;
        let bestFrom = reached.state[highest] ?? 0;
        if (skipped === 0) {
          const top = Math.min(highest, state + driftReach);
          for (let prev = Math.max(0, state - driftReach); prev <= top; prev++) {
            const total = (previous[prev] ?? 0) - driftCost * Math.abs(state - prev) * LINE_STEP_SEC;
            if (total > best) {
              best = total;
              bestFrom = prev;
            }
          }
        }
        if (best > (score[state] ?? 0)) {
          score[state] = best;
          fromLine[state] = before;
          fromState[state] = bestFrom;
        }
      }
    }

    const upToScore = new Float64Array(states);
    const upToState = new Int16Array(states);
    let top = 0;
    for (let state = 0; state < states; state++) {
      const start = base + shiftOf(state);
      score[state] =
        (score[state] ?? 0) +
        (start > vocals.durationSec && isPartial
          ? 0
          : start < 0 || start > vocals.durationSec
            ? OUTSIDE_COST
            : lineEvidence(line, start, stretch, activity, vocals));
      if ((score[state] ?? 0) > (score[top] ?? 0)) top = state;
      upToScore[state] = score[top] ?? 0;
      upToState[state] = top;
    }
    scores.push(score);
    bestUpTo.push({ score: upToScore, state: upToState });
    arrivals.push({ fromLine, fromState });
  });

  // The recording may also end before the last lines are sung.
  let line = lines.length - 1;
  let bestEnd = Number.NEGATIVE_INFINITY;
  for (let end = lines.length - 1; end >= Math.max(0, lines.length - 1 - MAX_SKIPPED_LINES); end--) {
    const total = (bestUpTo[end]?.score[states - 1] ?? 0) - skipCost(lines.length - 1 - end);
    if (total > bestEnd) {
      bestEnd = total;
      line = end;
    }
  }
  const starts: (number | null)[] = lines.map(() => null);
  let state = bestUpTo[line]?.state[states - 1] ?? reach;
  while (line >= 0) {
    starts[line] = Math.max(0, (expected[line] ?? 0) + shiftOf(state));
    const arrival = arrivals[line];
    line = arrival?.fromLine[state] ?? -1;
    state = arrival?.fromState[state] ?? reach;
  }
  if (isPartial) {
    followLastHeard(lines, starts, vocals.durationSec);
  }
  return { starts, score: bestEnd };
}

/** Nothing is known about lines after the end: carry on from the last one heard, at the same pace. */
function followLastHeard(
  lines: readonly TimedLine[],
  starts: (number | null)[],
  durationSec: number,
): void {
  const pace: number[] = [];
  let heard: { readonly at: number; readonly published: number } | null = null;
  let next = 0;
  lines.forEach((line, i) => {
    const at = starts[i] ?? null;
    if (at === null || at > durationSec - 2) return;
    if (heard && line.start - heard.published > 1) {
      pace.push((at - heard.at) / (line.start - heard.published));
    }
    heard = { at, published: line.start };
    next = i + 1;
  });
  const last = heard as { readonly at: number; readonly published: number } | null;
  if (!last) return;
  const stretch = percentileOf(pace, 0.5) || 1;
  for (let i = next; i < lines.length; i++) {
    starts[i] = last.at + ((lines[i]?.start ?? 0) - last.published) * stretch;
  }
}

/** How much it sounds like `line` starts at `start`. */
function lineEvidence(
  line: TimedLine,
  start: number,
  stretch: number,
  activity: Float64Array,
  vocals: VocalFeatures,
): number {
  const sung = line.sung * stretch;
  const inside = meanOf(activity, toFrame(start), toFrame(start + sung));
  const opening = meanOf(activity, toFrame(start), toFrame(start + Math.min(0.6, sung)));
  let evidence = 1.6 * onsetAt(vocals, start) + 1.2 * (inside - 0.5) + 0.8 * (opening - 0.5);
  // The pauses around a line tell similar lines apart: they should be as long as the lyrics say.
  const restAfter = Math.min(4, line.rest * stretch);
  if (restAfter > 0.4) {
    const quiet = 1 - meanOf(activity, toFrame(start + sung + 0.1), toFrame(start + sung + restAfter - 0.1));
    evidence += REST_WEIGHT * Math.min(1, restAfter / 1.5) * (quiet - 0.5);
  }
  const restBefore = Math.min(4, line.restBefore * stretch);
  if (restBefore > 0.4) {
    const quiet = 1 - meanOf(activity, toFrame(start - restBefore + 0.1), toFrame(start - 0.1));
    evidence += REST_WEIGHT * Math.min(1, restBefore / 1.5) * (quiet - 0.5);
  }
  return evidence;
}

function onsetAt({ onsets }: VocalFeatures, sec: number): number {
  return onsets[toFrame(sec)] ?? 0;
}

const toFrame = (sec: number): number => Math.round(sec / HOP_SEC);

/** Mean of a signal over `[from, to)` from its prefix sums; time outside the recording is silent. */
function meanOf(sums: Float64Array, from: number, to: number): number {
  const length = Math.max(1, to - from);
  const last = sums.length - 1;
  const a = Math.max(0, Math.min(last, from));
  const b = Math.max(0, Math.min(last, from + length));
  return ((sums[b] ?? 0) - (sums[a] ?? 0)) / length;
}

function prefixSum(values: Float32Array): Float64Array {
  const sums = new Float64Array(values.length + 1);
  for (let i = 0; i < values.length; i++) sums[i + 1] = (sums[i] ?? 0) + (values[i] ?? 0);
  return sums;
}

/** Let an onset count slightly around its exact frame, falling off within ~100 ms. */
function spread(onsets: Float32Array): Float32Array {
  const out = new Float32Array(onsets.length);
  for (let f = 0; f < onsets.length; f++) {
    let best = 0;
    for (let d = -5; d <= 5; d++) {
      best = Math.max(best, (onsets[f + d] ?? 0) * (1 - Math.abs(d) / 7));
    }
    out[f] = best;
  }
  return out;
}

function percentile(values: Float32Array, q: number): number {
  const sorted = Float32Array.from(values).sort();
  return sorted[Math.floor(q * (sorted.length - 1))] ?? 0;
}

function percentileOf(values: readonly number[], q: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(q * (sorted.length - 1))] ?? 0;
}

const WINDOW = Float32Array.from({ length: FFT_SIZE }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FFT_SIZE));
/** Bin edges of ~18 bands from 190 Hz to 5 kHz, evenly spaced to the ear. */
const BAND_EDGES = Array.from({ length: 19 }, (_, i) => Math.round(6 * (160 / 6) ** (i / 18))).filter(
  (edge, i, all) => i === 0 || edge > (all[i - 1] ?? 0),
);

const COS = Float32Array.from({ length: FFT_SIZE / 2 }, (_, i) => Math.cos((2 * Math.PI * i) / FFT_SIZE));
const SIN = Float32Array.from({ length: FFT_SIZE / 2 }, (_, i) => -Math.sin((2 * Math.PI * i) / FFT_SIZE));

/** In-place radix-2 FFT of `FFT_SIZE` points. */
function fft(re: Float32Array, im: Float32Array): void {
  for (let i = 1, j = 0; i < FFT_SIZE; i++) {
    let bit = FFT_SIZE >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j] ?? 0, re[i] ?? 0];
      [im[i], im[j]] = [im[j] ?? 0, im[i] ?? 0];
    }
  }
  for (let size = 2; size <= FFT_SIZE; size <<= 1) {
    const half = size >> 1;
    const step = FFT_SIZE / size;
    for (let start = 0; start < FFT_SIZE; start += size) {
      for (let k = 0; k < half; k++) {
        const a = start + k;
        const b = a + half;
        const c = COS[k * step] ?? 1;
        const s = SIN[k * step] ?? 0;
        const br = (re[b] ?? 0) * c - (im[b] ?? 0) * s;
        const bi = (re[b] ?? 0) * s + (im[b] ?? 0) * c;
        re[b] = (re[a] ?? 0) - br;
        im[b] = (im[a] ?? 0) - bi;
        re[a] = (re[a] ?? 0) + br;
        im[a] = (im[a] ?? 0) + bi;
      }
    }
  }
}

/** Raise when alignment improves enough that songs saved with an older version should be redone. */
export const VOCAL_SYNC_VERSION = 1;
/** Fit below which the vocals are too unclear, or the lyrics too different, to trust. */
const MIN_FIT = 0.3;
/** The published timing wins only if it fits clearly better than the new one. */
const FIT_TOLERANCE = 0.02;
/** Timing the user supplied themselves is kept unless it is clearly off. */
const MIN_GAIN_OVER_OWN_TIMING = 0.1;
/** Shorter gaps than this between lines are breaths, not breaks. */
const LINE_HOLD_SEC = 2.5;

/**
 * Retime a track to the vocals of this recording. Returns it unchanged, apart from noting that it
 * was tried, when the vocals do not clearly support the new timing.
 */
export function syncTrackToVocals(track: LyricsTrack, mono16k: Float32Array): LyricsTrack {
  if (!track.isSynced || track.lines.length === 0) {
    return track;
  }
  const tried: LyricsTrack = { ...track, vocalSync: { version: VOCAL_SYNC_VERSION, matched: false } };
  // Markers such as "♪" are not sung.
  const lines = track.lines.filter((line) => /[\p{L}\p{N}]/u.test(line.text));
  const vocals = analyzeVocals(mono16k);
  const alignment = alignLinesToVocals(lines, vocals);
  if (!alignment || Math.max(alignment.fitAfter, alignment.fitBefore) < MIN_FIT) {
    return tried;
  }
  const gain = alignment.fitAfter - alignment.fitBefore;
  if (track.source === 'user-pasted' && gain < MIN_GAIN_OVER_OWN_TIMING) {
    return { ...track, vocalSync: { version: VOCAL_SYNC_VERSION, matched: true } };
  }
  const best: LyricsAlignment =
    gain > -FIT_TOLERANCE
      ? alignment
      : { ...alignment, starts: lines.map((line) => line.start), stretch: 1 };
  return {
    ...tried,
    vocalSync: { version: VOCAL_SYNC_VERSION, matched: true },
    lines: retimeLines(lines, best, vocals, track.hasWordSync),
  };
}

/** Move lines and the words within them to their new times, dropping lines that are not sung. */
function retimeLines(
  lines: readonly LyricLine[],
  { starts, stretch }: LyricsAlignment,
  vocals: VocalFeatures,
  hasWordTimes: boolean,
): LyricLine[] {
  const sung = lines.flatMap((line, i) => {
    const start = starts[i] ?? null;
    return start === null ? [] : [{ line, start }];
  });
  return sung.map(({ line, start: exact }, i): LyricLine => {
    const start = round(exact);
    const limit = sung[i + 1]?.start ?? Math.max(start + 0.5, vocals.durationSec);
    const length = (line.end - line.start) * stretch;
    const end = round(Math.max(start + 0.2, Math.min(limit, start + length)));
    if (!hasWordTimes) {
      const words = spreadWords(line, start, limit, stretch, vocals);
      const lastSung = words[words.length - 1]?.end ?? end;
      // Hold a line until the next one, unless there is a real break in between.
      const heldEnd = limit - lastSung > LINE_HOLD_SEC ? lastSung + 0.3 : limit;
      return { ...line, start, end: round(Math.max(start + 0.2, heldEnd)), words };
    }
    // Real word times: keep their proportions, but never run past the end of the line.
    const scale = length > 0 ? Math.min(stretch, ((end - start) / length) * stretch) : stretch;
    const words = line.words.map((word): LyricWord => ({
      ...word,
      start: round(start + (word.start - line.start) * scale),
      end: round(start + (word.end - line.start) * scale),
    }));
    return { ...line, start, end, words };
  });
}

/** Lay a line's words over the moments it is actually being sung, skipping breaths. */
function spreadWords(
  line: LyricLine,
  start: number,
  limit: number,
  stretch: number,
  { activity }: VocalFeatures,
): LyricWord[] {
  const known = line.words.length > 0 ? line.words : line.text.split(/\s+/).filter(Boolean).map((word) => ({ word }));
  if (known.length === 0) return [];
  const weights = known.map(({ word }) => estimateWordWeight(word));
  const total = weights.reduce((sum, w) => sum + w, 0);

  // Singing time available: up to the first long pause that comes after enough time for the text.
  const enough = Math.min(limit - start, total * 0.045 * stretch);
  const from = toFrame(start);
  const to = Math.max(from + 1, toFrame(limit));
  let sungFrames: number[] = [];
  let quietRun = 0;
  for (let f = from; f < to; f++) {
    if ((activity[f] ?? 0) > 0.5) {
      quietRun = 0;
      sungFrames.push(f);
    } else {
      quietRun += 1;
      if (quietRun * HOP_SEC > 0.7 && (f - from) * HOP_SEC > enough) break;
    }
  }
  // Too little detected singing to go by: spread evenly instead.
  if (sungFrames.length * HOP_SEC < Math.min(0.3, enough * 0.4)) {
    const frames = Math.max(1, toFrame(Math.min(limit - start, Math.max(0.4, total * 0.09 * stretch))));
    sungFrames = Array.from({ length: frames }, (_, k) => from + k);
  }

  const timeAt = (share: number): number => {
    const index = Math.min(sungFrames.length - 1, Math.floor(share * sungFrames.length));
    return (sungFrames[index] ?? from) * HOP_SEC;
  };
  let done = 0;
  return known.map((word, i): LyricWord => {
    const wordStart = i === 0 ? start : timeAt(done / total);
    done += weights[i] ?? 0;
    const wordEnd = timeAt(done / total) + (i === known.length - 1 ? HOP_SEC : 0);
    return { ...word, start: round(wordStart), end: round(Math.min(limit, Math.max(wordStart + 0.04, wordEnd))) };
  });
}

const round = (sec: number): number => Math.round(sec * 1000) / 1000;
