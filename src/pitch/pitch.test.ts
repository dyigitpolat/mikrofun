import { describe, expect, it, vi } from 'vitest';
import type { LyricLine, MicPitchSample, NoteBar } from '../types/karaoke';
import {
  DEFAULT_OFFLINE_CLARITY_MIN,
  KaraokeScoringEngine,
  MedianPitchSmoother,
  circularSemitoneDistance,
  computeTotalLatencySec,
  detectBluetoothMicWarning,
  detectPitchMpm,
  extractMelodyFromVocalStem,
  filterBarsToLyricWindows,
  hzToMidi,
  midiToHz,
  midiToNoteName,
  readDeviceLatency,
  scoreSemitoneError,
  signedSemitoneError,
} from './index';

/** Synthesize a harmonically rich monophonic vocal wave (fundamental + 3 overtones + optional vibrato). */
function synthesizeHarmonicVocal(
  freqHz: number,
  durationSec: number,
  sampleRate: number,
  options?: { vibratoHz?: number; vibratoSemitones?: number; dcOffset?: number; amplitude?: number },
): Float32Array {
  const n = Math.round(durationSec * sampleRate);
  const out = new Float32Array(n);
  const vibHz = options?.vibratoHz ?? 0;
  const vibSt = options?.vibratoSemitones ?? 0;
  const dc = options?.dcOffset ?? 0;
  const amp = options?.amplitude ?? 0.35;

  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const instFreq = vibHz > 0 ? freqHz * 2 ** ((vibSt * Math.sin(2 * Math.PI * vibHz * t)) / 12) : freqHz;
    phase += (2 * Math.PI * instFreq) / sampleRate;
    // Vocal-like harmonic spectrum: strong fundamental + 2nd/3rd/4th harmonics.
    const val =
      0.55 * Math.sin(phase) +
      0.27 * Math.sin(2 * phase + 0.3) +
      0.12 * Math.sin(3 * phase + 0.7) +
      0.06 * Math.sin(4 * phase + 1.1);
    out[i] = amp * val + dc;
  }
  return out;
}

/** Deterministic pseudo-random noise burst with rhythmic syllable envelopes (simulates unpitched rap/speech). */
function synthesizeRapBurst(durationSec: number, sampleRate: number): Float32Array {
  const n = Math.round(durationSec * sampleRate);
  const out = new Float32Array(n);
  let seed = 0x12345678;
  for (let i = 0; i < n; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const white = (seed / 0xffffffff) * 2 - 1;
    const t = i / sampleRate;
    // Crisp 5 Hz rhythmic syllable envelope with sharp attacks.
    const syllPhase = (t * 5) % 1;
    const env = syllPhase < 0.12 ? syllPhase / 0.12 : Math.exp(-3.5 * (syllPhase - 0.12));
    out[i] = white * 0.25 * env;
  }
  return out;
}

function makeSample(overrides: Partial<MicPitchSample>): MicPitchSample {
  return {
    songTimeSec: 0,
    frequencyHz: 440,
    midi: 69,
    clarity: 0.96,
    rms: 0.08,
    voiced: true,
    ...overrides,
  };
}

describe('Pitch math & MPM detector (mpm.ts)', () => {
  it('converts Hz <-> MIDI and formats note names accurately', () => {
    expect(hzToMidi(440)).toBeCloseTo(69, 6);
    expect(hzToMidi(220)).toBeCloseTo(57, 6);
    expect(midiToHz(69)).toBeCloseTo(440, 6);
    expect(midiToHz(60)).toBeCloseTo(261.6256, 3);
    expect(midiToNoteName(69)).toBe('A4');
    expect(midiToNoteName(60)).toBe('C4');
    expect(midiToNoteName(57)).toBe('A3');
    expect(midiToNoteName(66.2)).toBe('F#4');
    expect(midiToNoteName(0)).toBe('—');
  });

  it('tracks synthetic 220 Hz and 440 Hz harmonic vocals within < 0.1 semitone', () => {
    const sr = 48000;
    const win220 = synthesizeHarmonicVocal(220, 0.03, sr, { dcOffset: 0.08 });
    const win440 = synthesizeHarmonicVocal(440, 0.03, sr, { dcOffset: -0.05 });

    const res220 = detectPitchMpm(win220, sr);
    const res440 = detectPitchMpm(win440, sr);

    expect(res220.voiced).toBe(true);
    expect(res220.clarity).toBeGreaterThan(0.92);
    expect(Math.abs(hzToMidi(res220.f0Hz) - 57)).toBeLessThan(0.1);

    expect(res440.voiced).toBe(true);
    expect(res440.clarity).toBeGreaterThan(0.92);
    expect(Math.abs(hzToMidi(res440.f0Hz) - 69)).toBeLessThan(0.1);
  });

  it('rejects silence and broadband noise', () => {
    const sr = 48000;
    const silence = new Float32Array(1024);
    const silentRes = detectPitchMpm(silence, sr);
    expect(silentRes.voiced).toBe(false);
    expect(silentRes.f0Hz).toBe(0);

    const noise = synthesizeRapBurst(0.03, sr);
    const noiseRes = detectPitchMpm(noise, sr);
    expect(noiseRes.voiced).toBe(false);
    expect(noiseRes.f0Hz).toBe(0);
  });

  it('suppresses single-frame octave flips via MedianPitchSmoother', () => {
    const smoother = new MedianPitchSmoother();
    expect(smoother.push(220)).toBe(220);
    expect(smoother.push(440)).toBe(330); // 2-sample warm-up average
    expect(smoother.push(221)).toBe(221); // median(220, 440, 221) = 221
    expect(smoother.push(219)).toBe(221); // median(440, 221, 219) = 221
    expect(smoother.push(220)).toBe(220); // octave spike completely gone
  });
});

describe('Mic tracker helpers (micTracker.ts)', () => {
  it('flags Bluetooth headsets and ignores wired/built-in mics', () => {
    expect(detectBluetoothMicWarning('AirPods Pro (Hands-Free AG Audio)')).toContain('Bluetooth mic detected');
    expect(detectBluetoothMicWarning('Sony WH-1000XM5')).toContain('HFP');
    expect(detectBluetoothMicWarning('MacBook Pro Microphone')).toBeNull();
    expect(detectBluetoothMicWarning('Shure MV7 USB')).toBeNull();
  });

  it('sums AudioContext, worklet, manual, and DSP latency cleanly', () => {
    const sec = computeTotalLatencySec(
      { baseLatency: 0.01, outputLatency: 0.025 },
      { manualOffsetMs: 40, dspLatencyMs: 70 },
    );
    // 0.01 + 0.025 + 0.021 + 0.04 + 0.07 = 0.166 s
    expect(sec).toBeCloseTo(0.166, 4);
  });

  it('never touches outputLatency in Firefox, where reading it can freeze the page', () => {
    const readOutputLatency = vi.fn(() => 0.025);
    const ctx = {
      baseLatency: 0.01,
      get outputLatency() {
        return readOutputLatency();
      },
    };
    const firefox = 'Mozilla/5.0 (X11; Linux x86_64; rv:162.0) Gecko/20100101 Firefox/162.0';
    expect(readDeviceLatency(ctx, firefox)).toEqual({ baseLatency: 0.01, outputLatency: 0 });
    expect(readOutputLatency).not.toHaveBeenCalled();
    expect(readDeviceLatency(ctx, 'Mozilla/5.0 Chrome/150.0 Safari/537.36').outputLatency).toBe(0.025);
  });
});

describe('Offline melody extractor & rap tagger (melodyExtractor.ts)', () => {
  it('quantizes synthetic sung notes with vibrato, preserves gaps, and tags rap bursts', () => {
    const sr = 16000;
    const silence03 = new Float32Array(Math.round(0.3 * sr));
    const noteA3 = synthesizeHarmonicVocal(220, 0.7, sr, { vibratoHz: 5.5, vibratoSemitones: 0.35 });
    const noteC4 = synthesizeHarmonicVocal(midiToHz(60), 0.7, sr);
    const rapPart = synthesizeRapBurst(0.65, sr);

    const totalLen = silence03.length * 3 + noteA3.length + noteC4.length + rapPart.length;
    const stem = new Float32Array(totalLen);
    let cursor = silence03.length;
    stem.set(noteA3, cursor);
    cursor += noteA3.length;
    // Touching note C4 immediately after A3 tests ~45 ms visual gap insertion.
    stem.set(noteC4, cursor);
    cursor += noteC4.length + silence03.length;
    stem.set(rapPart, cursor);

    const { frames, bars } = extractMelodyFromVocalStem(stem, sr, 0);
    expect(frames.length).toBeGreaterThan(100);

    const melodic = bars.filter((b) => !b.isRap);
    const rap = bars.filter((b) => b.isRap);

    expect(melodic.length).toBeGreaterThanOrEqual(2);
    expect(melodic[0]?.midi).toBe(57);
    expect(melodic[0]?.noteName).toBe('A3');
    expect(melodic[0]?.contour?.length).toBeGreaterThan(5);

    expect(melodic[1]?.midi).toBe(60);
    expect(melodic[1]?.noteName).toBe('C4');
    // Touching bars keep a ~45 ms separation gap.
    const gapSec = (melodic[1]?.startSec ?? 0) - (melodic[0]?.endSec ?? 0);
    expect(gapSec).toBeGreaterThanOrEqual(0.04);

    // Rhythmic unpitched burst is automatically tagged as a Rap bar.
    expect(rap.length).toBeGreaterThanOrEqual(1);
    expect(rap[0]?.noteName).toBe('RAP');

    // Passing `{ includeRapBars: false }` (used for Mid/Side preview DSP) emits only melodic bars.
    const melodicOnly = extractMelodyFromVocalStem(stem, sr, 0, { includeRapBars: false });
    expect(melodicOnly.bars.filter((b) => b.isRap)).toHaveLength(0);
    expect(melodicOnly.bars.length).toBe(melodic.length);
  });

  it('rejects low-frequency rhythmic drum rumble and quiet bleed as rap bars even when includeRapBars is true', () => {
    const sr = 16000;
    const durationSec = 1.2;
    const n = Math.round(durationSec * sr);
    const drumRumble = new Float32Array(n);

    // Simulate a centered 55 Hz kick/darbuka thump pattern (below singing F0 min 65 Hz, loud at ~-16 dBFS)
    // plus quiet -32 dBFS broadband bleed (above old -34 dBFS floor, below new -28 dBFS floor).
    let seed = 0x9e3779b9;
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const beatPhase = (t * 4) % 1;
      const thumpEnv = Math.exp(-8 * beatPhase);
      const thump = 0.28 * thumpEnv * Math.sin(2 * Math.PI * 55 * t);

      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const white = (seed / 0xffffffff) * 2 - 1;
      const quietBleed = white * 0.03; // ~ -35 dBFS RMS

      drumRumble[i] = thump + quietBleed;
    }

    const { bars } = extractMelodyFromVocalStem(drumRumble, sr, 0, { includeRapBars: true });
    expect(bars.filter((b) => b.isRap)).toHaveLength(0);
  });

  it('recovers melody under noisy centered backing with default 0.55 / 0.50 clarityMin while strict 0.72 rejects it', () => {
    const sr = 16000;
    const vocal = synthesizeHarmonicVocal(220, 0.8, sr, { amplitude: 0.3 });
    const noisyMix = new Float32Array(vocal.length);

    // Add broadband centered-instrument clutter that pulls MPM clarity into ~0.58..0.68
    // (below strict 0.72, above default 0.55 and Fast Mode 0.50).
    let seed = 0x51a7c3d1;
    for (let i = 0; i < vocal.length; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const noise = ((seed / 0xffffffff) * 2 - 1) * 0.22;
      noisyMix[i] = (vocal[i] ?? 0) + noise;
    }

    const strictRes = extractMelodyFromVocalStem(noisyMix, sr, 0, {
      includeRapBars: false,
      clarityMin: 0.72,
    });
    const defaultRes = extractMelodyFromVocalStem(noisyMix, sr, 0, {
      includeRapBars: false,
    });
    const fastModeRes = extractMelodyFromVocalStem(noisyMix, sr, 0, {
      includeRapBars: false,
      clarityMin: 0.5,
    });

    expect(DEFAULT_OFFLINE_CLARITY_MIN).toBe(0.55);
    expect(strictRes.bars).toHaveLength(0);
    expect(defaultRes.bars.length).toBeGreaterThanOrEqual(1);
    expect(defaultRes.bars[0]?.midi).toBe(57);
    expect(fastModeRes.bars.length).toBeGreaterThanOrEqual(1);
    expect(fastModeRes.bars[0]?.midi).toBe(57);
  });

  it('gates extracted frames and bars strictly to activeIntervals (+-0.35 s padding)', () => {
    const sr = 16000;
    const totalSec = 5.0;
    const stem = new Float32Array(Math.round(totalSec * sr));

    // Instrumental intro melody at 0.2..1.0 s (A3 = 57) — outside lyrics
    const introTone = synthesizeHarmonicVocal(220, 0.8, sr);
    stem.set(introTone, Math.round(0.2 * sr));

    // Sung lyric line melody at 2.2..3.0 s (C4 = 60) — inside activeIntervals
    const lyricTone = synthesizeHarmonicVocal(midiToHz(60), 0.8, sr);
    stem.set(lyricTone, Math.round(2.2 * sr));

    // Interlude melody at 4.0..4.8 s (E4 = 64) — outside lyrics
    const outroTone = synthesizeHarmonicVocal(midiToHz(64), 0.8, sr);
    stem.set(outroTone, Math.round(4.0 * sr));

    const unfiltered = extractMelodyFromVocalStem(stem, sr, 0, { includeRapBars: false });
    expect(unfiltered.bars.length).toBeGreaterThanOrEqual(3);

    const gated = extractMelodyFromVocalStem(stem, sr, 0, {
      includeRapBars: false,
      activeIntervals: [{ start: 2.2, end: 3.0 }],
    });

    expect(gated.bars).toHaveLength(1);
    expect(gated.bars[0]?.midi).toBe(60);
    expect(gated.bars[0]?.startSec).toBeGreaterThanOrEqual(1.85);
    expect(gated.bars[0]?.endSec).toBeLessThanOrEqual(3.35);

    // Every voiced frame also respects the [start - 0.35, end + 0.35] window.
    const voicedFrames = gated.frames.filter((f) => f.voiced);
    expect(voicedFrames.length).toBeGreaterThan(10);
    for (const f of voicedFrames) {
      expect(f.timeSec).toBeGreaterThanOrEqual(2.2 - 0.35);
      expect(f.timeSec).toBeLessThanOrEqual(3.0 + 0.35);
    }
  });

  it('filterBarsToLyricWindows drops phantom intro/interlude bars while keeping lyric & ±0.65s padded bars', () => {
    const sampleContour = [
      { timeSec: 25.0, midi: 60.1 },
      { timeSec: 25.2, midi: 60.0 },
    ] as const;
    const bars: readonly NoteBar[] = [
      // Phantom solo-instrument bleed during 24s instrumental intro (0..24s)
      { id: 0, startSec: 2.0, endSec: 2.8, midi: 64, noteName: 'E4', isRap: false },
      { id: 1, startSec: 12.5, endSec: 13.4, midi: 67, noteName: 'G4', isRap: false },
      { id: 2, startSec: 22.8, endSec: 23.2, midi: 62, noteName: 'D4', isRap: false }, // ends 0.8s before line 1 -> outside 0.65s pad
      // Breathy attack overlapping the leading 0.65s padding of line 1 (24.0 - 0.65 = 23.35)
      { id: 3, startSec: 23.1, endSec: 23.5, midi: 60, noteName: 'C4', isRap: false },
      // Core sung note inside line 1 (24.0..28.0) with vibrato contour preserved
      { id: 4, startSec: 24.8, endSec: 25.6, midi: 60, noteName: 'C4', isRap: false, contour: sampleContour },
      // Trailing vibrato overlapping the trailing 0.65s padding of line 1 (28.0 + 0.65 = 28.65)
      { id: 5, startSec: 28.4, endSec: 28.9, midi: 62, noteName: 'D4', isRap: false },
      // Phantom bleed during mid-song instrumental break (28.65..39.35)
      { id: 6, startSec: 33.0, endSec: 34.2, midi: 65, noteName: 'F4', isRap: false },
      // Sung note inside line 2 (40.0..44.0)
      { id: 7, startSec: 40.5, endSec: 41.3, midi: 64, noteName: 'E4', isRap: false },
      // Phantom outro bleed well past line 2 (44.0 + 0.65 = 44.65)
      { id: 8, startSec: 47.0, endSec: 48.0, midi: 60, noteName: 'C4', isRap: false },
    ];

    const lines: readonly LyricLine[] = [
      { start: 24.0, end: 28.0, text: 'First sung line', words: [] },
      { start: 40.0, end: 44.0, text: 'Second sung line', words: [] },
    ];

    // Empty lines returns all bars unchanged (same reference).
    expect(filterBarsToLyricWindows(bars, [])).toBe(bars);

    // Default userOffsetMs = 0, padSec = 0.65
    const filtered = filterBarsToLyricWindows(bars, lines);
    expect(filtered.map((b) => b.id)).toEqual([3, 4, 5, 7]);
    // Preserves bar IDs and vibrato contours non-destructively.
    expect(filtered[1]?.contour).toEqual(sampleContour);

    // Positive userOffsetMs (+1000 ms shifts line 1 window to [24.35, 29.65]):
    // drops bar 3 (ends 23.5 < 24.35), keeps 4, 5, 7.
    const shiftedPos = filterBarsToLyricWindows(bars, lines, 1000);
    expect(shiftedPos.map((b) => b.id)).toEqual([4, 5, 7]);

    // Negative userOffsetMs (-1000 ms shifts line 1 window to [22.35, 27.65]):
    // brings bar 2 (22.8..23.2) inside window, drops bar 5 (starts 28.4 > 27.65).
    const shiftedNeg = filterBarsToLyricWindows(bars, lines, -1000);
    expect(shiftedNeg.map((b) => b.id)).toEqual([2, 3, 4, 7]);
  });
});

describe('Karaoke scoring engine (scoring.ts)', () => {
  it('computes circular mod-12 octave-invariant and exact-octave semitone distances', () => {
    expect(circularSemitoneDistance(57, 69, true)).toBeCloseTo(0, 6);
    expect(circularSemitoneDistance(57, 69, false)).toBeCloseTo(12, 6);
    expect(signedSemitoneError(56.7, 69, true)).toBeCloseTo(-0.3, 6);
    expect(signedSemitoneError(81.4, 69, true)).toBeCloseTo(0.4, 6);
    expect(circularSemitoneDistance(63, 69, true)).toBeCloseTo(6, 6);
  });

  it('evaluates smooth cosine tolerance curve at all boundary points', () => {
    expect(scoreSemitoneError(0)).toEqual({ accuracy: 1, grade: 'perfect' });
    expect(scoreSemitoneError(0.5)).toEqual({ accuracy: 1, grade: 'perfect' });

    const midGood = scoreSemitoneError(0.875);
    expect(midGood.grade).toBe('good');
    expect(midGood.accuracy).toBeCloseTo(0.75, 4);

    const edgeGood = scoreSemitoneError(1.25);
    expect(edgeGood.grade).toBe('good');
    expect(edgeGood.accuracy).toBeCloseTo(0.5, 4);

    const midOk = scoreSemitoneError(1.625);
    expect(midOk.grade).toBe('ok');
    expect(midOk.accuracy).toBeCloseTo(0.25, 4);

    const edgeOk = scoreSemitoneError(2.0);
    expect(edgeOk.grade).toBe('ok');
    expect(edgeOk.accuracy).toBeCloseTo(0, 4);

    expect(scoreSemitoneError(2.1)).toEqual({ accuracy: 0, grade: 'miss' });
  });

  it('forgives attack/release grace scoops, scores rap on RMS, rewards vibrato, and ranks on 10,000-pt scale', () => {
    const bars: NoteBar[] = [
      { id: 0, startSec: 1.0, endSec: 2.0, midi: 69, noteName: 'A4', isRap: false },
      { id: 1, startSec: 2.5, endSec: 3.5, midi: 69, noteName: 'RAP', isRap: true },
    ];
    const engine = new KaraokeScoringEngine(bars);

    // 1. Attack grace (first 60 ms of bar 0): unvoiced/scooping voice is forgiven as 'inactive'.
    const scoop = engine.evaluateSample(makeSample({ songTimeSec: 1.02, voiced: false, midi: 0, frequencyHz: 0 }));
    expect(scoop.grade).toBe('inactive');
    expect(engine.getState().counts.miss).toBe(0);

    // 2. Sustained singing 1 octave down (A3 = 57) with natural 5.5 Hz ±0.65 st vibrato -> S-rank!
    for (let i = 0; i < 40; i++) {
      const t = 1.08 + i * 0.02;
      const vib = 0.65 * Math.sin(2 * Math.PI * 5.5 * (t - 1.08));
      const res = engine.evaluateSample(makeSample({ songTimeSec: t, midi: 57 + vib, rms: 0.08 }));
      expect(res.activeNoteId).toBe(0);
      expect(res.grade === 'perfect' || res.grade === 'good').toBe(true);
    }

    // 3. Release grace (last 50 ms): dropping voice early does not cause a miss.
    const release = engine.evaluateSample(makeSample({ songTimeSec: 1.98, voiced: false, midi: 0, frequencyHz: 0 }));
    expect(release.grade).toBe('inactive');

    // 4. Rap bar: unvoiced rhythmic speech (midi = 0, rms = 0.06) scores 'rap-hit'.
    for (let i = 0; i < 20; i++) {
      const t = 2.6 + i * 0.03;
      const rapRes = engine.evaluateSample(makeSample({ songTimeSec: t, voiced: false, midi: 0, frequencyHz: 0, rms: 0.06 }));
      expect(rapRes.grade).toBe('rap-hit');
      expect(rapRes.isRap).toBe(true);
      expect(rapRes.semitoneError).toBeNull();
    }

    const summary = engine.getState();
    expect(summary.totalScore).toBeGreaterThanOrEqual(9000);
    expect(summary.totalScore).toBeLessThanOrEqual(10000);
    expect(summary.pitchScore).toBeGreaterThanOrEqual(7800);
    expect(summary.phraseBonus).toBeGreaterThanOrEqual(700);
    expect(summary.prosodyBonus).toBeGreaterThanOrEqual(700);
    expect(summary.rank).toBe('S');
    expect(summary.counts.miss).toBe(0);
  });
});
