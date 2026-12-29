/** Fits lyrics to synthetic singing whose timing is known exactly. */

import { describe, expect, it } from 'vitest';
import type { LyricLine, LyricsTrack } from '../types/karaoke';
import { VOCAL_SYNC_VERSION, syncTrackToVocals } from './vocalAligner';

const SAMPLE_RATE = 16000;
const SYLLABLES = ['la', 'mi', 'no', 'ra', 'tu', 'ke', 'so', 'vi'];
/** Syllables and following pause (seconds) of each line: irregular, like real verses. */
const VERSE: readonly (readonly [number, number])[] = [
  [7, 0.6], [9, 0.5], [6, 1.6], [11, 0.4], [5, 3.8], [8, 0.7], [10, 0.5], [4, 1.1], [12, 0.6], [7, 6.5],
  [9, 0.5], [6, 0.8], [8, 2.2], [13, 0.5], [5, 0.9], [7, 0.6], [10, 4.4], [6, 0.7], [9, 0.5], [11, 1.4],
  [4, 0.8], [8, 0.6], [12, 1.0], [6, 0.5],
];
const SYLLABLE_SEC = 0.24;

const lines: LyricLine[] = [];
{
  let at = 9;
  VERSE.forEach(([count, pause], i) => {
    // The number makes every line's text unique.
    const text = Array.from({ length: count }, (_, k) => `${SYLLABLES[(i * 3 + k) % SYLLABLES.length]}${k === 0 ? i : ''}`).join(' ');
    const next = at + count * SYLLABLE_SEC + pause;
    lines.push({ start: at, end: next, text, words: [] });
    at = next;
  });
}
const SONG_SEC = 9 + (lines.at(-1)?.end ?? 0);
const track = (extra: Partial<LyricsTrack> = {}): LyricsTrack => ({
  source: 'lrclib', isSynced: true, hasWordSync: false, offsetMs: 0, lines, plainLyrics: '', ...extra,
});

/** Sing the verse with each syllable moved by `when` (`null`: left out of this recording). */
function sing(when: (sec: number) => number | null, durationSec: number, backing = 0.004): Float32Array {
  const out = new Float32Array(Math.round(durationSec * SAMPLE_RATE));
  let seed = 7;
  for (let i = 0; i < out.length; i++) {
    seed = (seed * 16807) % 2147483647;
    out[i] = backing * (seed / 1073741823 - 1);
  }
  lines.forEach((line, i) => {
    const count = VERSE[i]?.[0] ?? 0;
    for (let k = 0; k < count; k++) {
      const start = when(line.start + k * SYLLABLE_SEC);
      const stop = when(line.start + (k + 0.86) * SYLLABLE_SEC);
      if (start === null || stop === null) continue;
      const pitch = 180 + 25 * ((i * 5 + k * 3) % 7);
      const from = Math.round(start * SAMPLE_RATE);
      const length = Math.round((stop - start) * SAMPLE_RATE);
      for (let n = 0; n < length; n++) {
        const envelope = Math.min(1, n / 240) * Math.min(1, (length - n) / 480);
        let sample = 0;
        for (let h = 1; h <= 8; h++) sample += Math.sin((2 * Math.PI * pitch * h * n) / SAMPLE_RATE) / h;
        if (from + n < out.length) out[from + n] = (out[from + n] ?? 0) + 0.12 * envelope * sample;
      }
    }
  });
  return out;
}

const breakAt = (lines[10]?.start ?? 0) - 3;
const cutFrom = (lines[5]?.start ?? 0) - 1;
const cutTo = (lines[8]?.start ?? 0) - 0.3;

describe('syncTrackToVocals', () => {
  it.each<[string, (sec: number) => number | null, number]>([
    ['the same recording', (t) => t, SONG_SEC],
    ['a longer intro', (t) => t + 17.4, SONG_SEC + 18],
    ['a trimmed start', (t) => t - 6.2, SONG_SEC - 6],
    ['a slower tempo', (t) => t * 1.05, SONG_SEC * 1.05],
    ['a faster tempo after a short intro', (t) => t * 0.94 + 4, SONG_SEC],
    ['a longer break in the middle', (t) => (t > breakAt ? t + 11 : t), SONG_SEC + 11],
    ['a missing section', (t) => (t < cutFrom ? t : t < cutTo ? null : t - (cutTo - cutFrom)), SONG_SEC],
    ['drifting live timing', (t) => t + 2 + 0.8 * Math.sin(t / 14), SONG_SEC + 4],
  ])('follows %s', (_name, when, durationSec) => {
    const synced = syncTrackToVocals(track(), sing(when, durationSec));
    expect(synced.vocalSync).toEqual({ version: VOCAL_SYNC_VERSION, matched: true });
    const expected = lines.flatMap((line) => {
      const start = when(line.start);
      return start === null ? [] : [{ text: line.text, start }];
    });
    for (const { text, start } of expected) {
      const found = synced.lines.find((line) => line.text === text);
      expect(found, text).toBeDefined();
      expect(Math.abs((found?.start ?? 0) - start), text).toBeLessThan(0.25);
    }
  });

  it('fits the sung part when only the start of a song was prepared', () => {
    const synced = syncTrackToVocals(track(), sing((t) => t + 21, 70));
    expect(synced.vocalSync?.matched).toBe(true);
    const within = lines.filter((line) => line.start + 21 < 66);
    expect(within.length).toBeGreaterThan(8);
    within.forEach((line, i) => {
      expect(Math.abs((synced.lines[i]?.start ?? 0) - line.start - 21), line.text).toBeLessThan(0.25);
    });
    // The rest keeps following, for when the whole song is there.
    expect(Math.abs((synced.lines.at(-1)?.start ?? 0) - (lines.at(-1)?.start ?? 0) - 21)).toBeLessThan(1);
  });

  it('keeps timing the user pasted when it already fits, and corrects it when it is clearly off', () => {
    const pasted = track({ source: 'user-pasted' });
    expect(syncTrackToVocals(pasted, sing((t) => t, SONG_SEC)).lines).toBe(lines);
    const moved = syncTrackToVocals(pasted, sing((t) => t + 12, SONG_SEC + 12));
    expect(Math.abs((moved.lines[4]?.start ?? 0) - (lines[4]?.start ?? 0) - 12)).toBeLessThan(0.25);
  });

  it('highlights words while they are sung, in order, and lets a line go in a real break', () => {
    const synced = syncTrackToVocals(track(), sing((t) => t * 1.04 + 5, SONG_SEC * 1.04 + 5));
    synced.lines.forEach((line, i) => {
      const count = VERSE[i]?.[0] ?? 0;
      expect(line.words).toHaveLength(count);
      line.words.forEach((word, k) => {
        const sungAt = ((lines[i]?.start ?? 0) + k * SYLLABLE_SEC) * 1.04 + 5;
        expect(Math.abs(word.start - sungAt), `${line.text} / ${k}`).toBeLessThan(0.35);
        expect(word.end).toBeGreaterThan(word.start);
        expect(word.start).toBeGreaterThanOrEqual((line.words[k - 1]?.start ?? 0));
      });
      const next = synced.lines[i + 1];
      if (next) expect(line.end).toBeLessThanOrEqual(next.start + 0.001);
      if ((VERSE[i]?.[1] ?? 0) > 3.5) expect((next?.start ?? 0) - line.end).toBeGreaterThan(2);
    });
  });

  it('keeps real word times in proportion', () => {
    const worded = lines.map((line) => ({
      ...line,
      words: line.text.split(' ').map((word, k) => ({
        word, start: line.start + k * SYLLABLE_SEC, end: line.start + (k + 1) * SYLLABLE_SEC,
      })),
    }));
    const synced = syncTrackToVocals(track({ hasWordSync: true, lines: worded }), sing((t) => t + 8, SONG_SEC + 8));
    const word = synced.lines[3]?.words[4];
    expect(Math.abs((word?.start ?? 0) - ((worded[3]?.words[4]?.start ?? 0) + 8))).toBeLessThan(0.2);
  });

  it('leaves the timing alone without usable vocals, but remembers trying', () => {
    const silent = syncTrackToVocals(track(), new Float32Array(SAMPLE_RATE * 100));
    expect(silent.lines).toBe(lines);
    expect(silent.vocalSync).toEqual({ version: VOCAL_SYNC_VERSION, matched: false });
    const plain = track({ isSynced: false });
    expect(syncTrackToVocals(plain, sing((t) => t, SONG_SEC))).toBe(plain);
  });
});
