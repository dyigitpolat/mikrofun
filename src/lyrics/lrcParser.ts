/**
 * LRC, Enhanced LRC (ELRC), and LRCLIB v2 YAML `lyricsfile` parsers, plus
 * proportional word-sweep interpolation and immutable track offset utilities.
 */

import type { LyricLine, LyricWord, LyricsTrack } from '../types/karaoke';

const LINE_TS_RE = /\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]/g;
const META_LRC_RE = /^\[([a-zA-Z]+)\s*:\s*(.*?)\]\s*$/;
const WORD_TS_RE = /<(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?>/g;
const DEFAULT_LAST_LINE_DURATION_SEC = 3.0;

function roundSec(sec: number): number {
  return Math.round(sec * 10000) / 10000;
}

function parseTimestampSec(minStr: string, secStr: string, fracStr?: string): number {
  const minutes = Number.parseInt(minStr, 10);
  const seconds = Number.parseInt(secStr, 10);
  let frac = 0;
  if (fracStr) {
    if (fracStr.length === 1) {
      frac = Number.parseInt(fracStr, 10) / 10;
    } else if (fracStr.length === 2) {
      frac = Number.parseInt(fracStr, 10) / 100;
    } else {
      frac = Number.parseInt(fracStr.slice(0, 3), 10) / 1000;
    }
  }
  return roundSec(minutes * 60 + seconds + frac);
}

function parseElrcWords(body: string, lineStartSec: number): LyricWord[] {
  const matches = Array.from(body.matchAll(WORD_TS_RE));
  if (matches.length === 0) {
    return [];
  }

  const rawItems: Array<{ start: number; text: string }> = [];
  const firstMatch = matches[0];
  if (firstMatch && firstMatch.index !== undefined && firstMatch.index > 0) {
    const prefix = body.slice(0, firstMatch.index).trim();
    if (prefix) {
      rawItems.push({ start: lineStartSec, text: prefix });
    }
  }

  for (let i = 0; i < matches.length; i++) {
    const match = matches[i];
    if (!match || match.index === undefined) {
      continue;
    }
    const ts = parseTimestampSec(match[1] ?? '0', match[2] ?? '0', match[3]);
    const nextMatch = matches[i + 1];
    const nextStart = nextMatch?.index ?? body.length;
    const chunk = body.slice(match.index + match[0].length, nextStart).trim();
    rawItems.push({ start: ts, text: chunk });
  }

  const words: LyricWord[] = [];
  for (let i = 0; i < rawItems.length; i++) {
    const item = rawItems[i];
    if (!item || !item.text) {
      continue;
    }
    const nextItem = rawItems[i + 1];
    const endTs = Math.max(item.start, nextItem ? nextItem.start : roundSec(item.start + 0.4));
    const tokens = item.text.split(/\s+/).filter((t) => t.length > 0);

    if (tokens.length === 1 && tokens[0]) {
      words.push({ word: tokens[0], start: item.start, end: endTs, confidence: 1.0 });
    } else if (tokens.length > 1) {
      const span = Math.max(endTs - item.start, 0.05 * tokens.length);
      const step = span / tokens.length;
      for (let j = 0; j < tokens.length; j++) {
        const token = tokens[j];
        if (!token) continue;
        words.push({
          word: token,
          start: roundSec(item.start + j * step),
          end: roundSec(item.start + (j + 1) * step),
          confidence: 1.0,
        });
      }
    }
  }
  return words;
}

function finalizeLineEnds(
  entries: Array<{ start: number; end: number | null; text: string; words: LyricWord[] }>,
): LyricLine[] {
  entries.sort((a, b) => a.start - b.start);

  return entries.map((entry, idx) => {
    const next = entries[idx + 1];
    const lastWord = entry.words[entry.words.length - 1];
    let end: number;

    if (entry.end !== null) {
      end = Math.max(entry.start, entry.end);
    } else if (next) {
      end = lastWord
        ? roundSec(Math.min(Math.max(lastWord.end, entry.start), next.start))
        : roundSec(Math.max(entry.start, next.start));
    } else {
      end = lastWord
        ? roundSec(Math.max(lastWord.end, entry.start))
        : roundSec(entry.start + DEFAULT_LAST_LINE_DURATION_SEC);
    }

    return {
      start: entry.start,
      end,
      text: entry.text,
      words: entry.words,
    };
  });
}

/**
 * Parse standard LRC and Enhanced LRC (ELRC) text into chronologically sorted `LyricLine[]`.
 *
 * Supports:
 * - `[mm:ss.xx]` and `[mm:ss.xxx]` timestamps
 * - Multi-timestamp compressed chorus lines (`[00:10.00][01:02.00]Chorus`)
 * - `[offset:±ms]` header tag (standard LRC spec: positive offset shifts lyrics earlier)
 * - Inline ELRC word tags `<mm:ss.xx>word`
 */
export function parseLrc(rawLrc: string): LyricLine[] {
  let offsetMs = 0;
  const entries: Array<{ start: number; end: number | null; text: string; words: LyricWord[] }> =
    [];

  for (const rawLine of rawLrc.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) {
      continue;
    }

    const tsMatches = Array.from(line.matchAll(LINE_TS_RE));
    if (tsMatches.length === 0) {
      const meta = META_LRC_RE.exec(line);
      if (meta && meta[1]?.toLowerCase() === 'offset' && meta[2]) {
        const parsedOffset = Number.parseFloat(meta[2].trim());
        if (Number.isFinite(parsedOffset)) {
          offsetMs = parsedOffset;
        }
      }
      continue;
    }

    const body = line.replace(LINE_TS_RE, '').trim();
    const plainText = body.replace(WORD_TS_RE, ' ').replace(/\s+/g, ' ').trim();
    const hasWordTags = /<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>/.test(body);

    for (const m of tsMatches) {
      const start = parseTimestampSec(m[1] ?? '0', m[2] ?? '0', m[3]);
      const words = hasWordTags ? parseElrcWords(body, start) : [];
      // A timestamp without text marks where the previous line stops.
      entries.push({ start, end: null, text: plainText, words });
    }
  }

  // Standard LRC spec: positive [offset:+X] speeds up lyrics (shifts displayed times earlier).
  if (offsetMs !== 0) {
    const shiftSec = -offsetMs / 1000;
    for (const entry of entries) {
      entry.start = roundSec(Math.max(0, entry.start + shiftSec));
      entry.words = entry.words.map((w) => {
        const start = roundSec(Math.max(0, w.start + shiftSec));
        const end = roundSec(Math.max(start, w.end + shiftSec));
        return { ...w, start, end };
      });
    }
  }

  return finalizeLineEnds(entries).filter((line) => line.text || line.words.length > 0);
}

function unquoteYamlScalar(raw: string): string {
  const val = raw.trim();
  if (val.length >= 2 && val.startsWith("'") && val.endsWith("'")) {
    return val.slice(1, -1).replace(/''/g, "'");
  }
  if (val.length >= 2 && val.startsWith('"') && val.endsWith('"')) {
    try {
      const parsed: unknown = JSON.parse(val);
      return typeof parsed === 'string' ? parsed : val.slice(1, -1);
    } catch {
      return val.slice(1, -1);
    }
  }
  return val;
}

interface RawYamlWord {
  text?: string;
  start_ms?: string;
  end_ms?: string;
}

interface RawYamlLine {
  text?: string;
  start_ms?: string;
  end_ms?: string;
  words: RawYamlWord[];
}

function assignYamlField(target: Record<string, unknown>, rawPair: string): void {
  const colonIdx = rawPair.indexOf(':');
  if (colonIdx <= 0) {
    return;
  }
  const key = rawPair.slice(0, colonIdx).trim();
  const value = unquoteYamlScalar(rawPair.slice(colonIdx + 1));
  target[key] = value;
}

/**
 * Zero-dependency parser for LRCLIB v2 YAML `lyricsfile` word-by-word sync payloads.
 *
 * Parses canonical LRCLIB `version: '1.0'` structures:
 * ```yaml
 * lines:
 * - text: I've been tryna call
 *   start_ms: 27100
 *   end_ms: 28198
 *   words:
 *   - text: 'I''ve '
 *     start_ms: 27139
 * ```
 */
export function parseLyricsfileYaml(rawYaml: string): LyricLine[] {
  const rawLines: RawYamlLine[] = [];
  let inLines = false;
  let inWords = false;
  let curLine: RawYamlLine | null = null;
  let curWord: RawYamlWord | null = null;

  for (const raw of rawYaml.split(/\r?\n/)) {
    const trimmed = raw.trim();
    if (!trimmed || trimmed.startsWith('#')) {
      continue;
    }
    const indent = raw.length - raw.trimStart().length;

    if (indent === 0 && trimmed === 'lines:') {
      inLines = true;
      inWords = false;
      continue;
    }
    if (!inLines) {
      continue;
    }
    if (indent === 0 && !trimmed.startsWith('- ')) {
      // Reached a new top-level YAML key after `lines:`.
      inLines = false;
      continue;
    }

    if (indent === 0 && trimmed.startsWith('- ')) {
      curLine = { words: [] };
      rawLines.push(curLine);
      inWords = false;
      curWord = null;
      assignYamlField(curLine as unknown as Record<string, unknown>, trimmed.slice(2));
    } else if (curLine && indent === 2) {
      if (trimmed === 'words:') {
        inWords = true;
      } else if (trimmed.startsWith('- ')) {
        inWords = true;
        curWord = {};
        curLine.words.push(curWord);
        assignYamlField(curWord as unknown as Record<string, unknown>, trimmed.slice(2));
      } else {
        inWords = false;
        assignYamlField(curLine as unknown as Record<string, unknown>, trimmed);
      }
    } else if (curWord && inWords && indent >= 4) {
      assignYamlField(curWord as unknown as Record<string, unknown>, trimmed);
    }
  }

  const entries: Array<{ start: number; end: number | null; text: string; words: LyricWord[] }> =
    [];

  for (const item of rawLines) {
    if (item.start_ms === undefined) {
      continue;
    }
    const startMs = Number.parseFloat(item.start_ms);
    if (!Number.isFinite(startMs)) {
      continue;
    }
    const startSec = roundSec(startMs / 1000);
    const parsedEndMs = item.end_ms !== undefined ? Number.parseFloat(item.end_ms) : Number.NaN;
    const endSec = Number.isFinite(parsedEndMs) ? roundSec(parsedEndMs / 1000) : null;

    const words: LyricWord[] = [];
    for (let i = 0; i < item.words.length; i++) {
      const w = item.words[i];
      if (!w || w.start_ms === undefined) {
        continue;
      }
      const wText = (w.text ?? '').trim();
      const wStartMs = Number.parseFloat(w.start_ms);
      if (!wText || !Number.isFinite(wStartMs)) {
        continue;
      }
      const wStart = roundSec(wStartMs / 1000);
      const nextWord = item.words[i + 1];
      const nextStartMs =
        nextWord?.start_ms !== undefined ? Number.parseFloat(nextWord.start_ms) : Number.NaN;
      const explicitEndMs = w.end_ms !== undefined ? Number.parseFloat(w.end_ms) : Number.NaN;

      let wEnd: number;
      if (Number.isFinite(explicitEndMs)) {
        wEnd = roundSec(explicitEndMs / 1000);
      } else if (Number.isFinite(nextStartMs)) {
        wEnd = roundSec(nextStartMs / 1000);
      } else if (endSec !== null) {
        wEnd = Math.max(wStart, endSec);
      } else {
        wEnd = roundSec(wStart + 0.35);
      }

      words.push({ word: wText, start: wStart, end: Math.max(wStart, wEnd), confidence: 1.0 });
    }

    const text = (item.text ?? '').trim() || words.map((w) => w.word).join(' ');
    if (text || words.length > 0) {
      entries.push({ start: startSec, end: endSec, text, words });
    }
  }

  return finalizeLineEnds(entries);
}

export function estimateWordWeight(word: string): number {
  // Weight Korean/CJK syllables slightly higher since 1 Hangul block = 1 full syllable.
  let weight = 0;
  for (const ch of word) {
    const code = ch.charCodeAt(0);
    if (code >= 0xac00 && code <= 0xd7a3) {
      weight += 2.2;
    } else if (/[\p{L}\p{N}]/u.test(ch)) {
      weight += 1.0;
    }
  }
  return Math.max(1, weight);
}

/**
 * Distribute readable word-level karaoke timings proportionally across a line's `[start, end]`
 * window when only line-level LRC timestamps are available.
 *
 * Returns `line` unchanged if it already carries word-level timestamps.
 */
export function interpolateLineWords(line: LyricLine): LyricLine {
  if (line.words.length > 0) {
    return line;
  }
  const tokens = line.text.trim().split(/\s+/).filter((t) => t.length > 0);
  if (tokens.length === 0) {
    return line;
  }

  // Cap effective singing span on lines followed by long instrumental breaks.
  const rawSpan = Math.max(0.2, line.end - line.start);
  const maxSingingSpan = Math.max(2.5, tokens.length * 0.85);
  const span = Math.min(rawSpan, maxSingingSpan);

  const weights = tokens.map(estimateWordWeight);
  const totalWeight = weights.reduce((sum, w) => sum + w, 0);

  let cursor = line.start;
  const words: LyricWord[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i];
    const w = weights[i] ?? 1;
    if (!token) continue;
    const dur = (span * w) / totalWeight;
    const start = roundSec(cursor);
    const end = roundSec(Math.min(line.end, cursor + dur));
    words.push({ word: token, start, end: Math.max(start, end) });
    cursor += dur;
  }

  return { ...line, words };
}

/**
 * Pure immutable helper returning a new `LyricsTrack` shifted by `offsetMs`
 * (`+` delays lyrics, `-` advances lyrics; timestamps clamp at `0`).
 */
export function applyOffsetToTrack(track: LyricsTrack, offsetMs: number): LyricsTrack {
  if (offsetMs === 0) {
    return track;
  }
  const shiftSec = offsetMs / 1000;
  const shiftedLines: LyricLine[] = track.lines.map((line) => {
    const start = roundSec(Math.max(0, line.start + shiftSec));
    const end = roundSec(Math.max(start, line.end + shiftSec));
    const words: LyricWord[] = line.words.map((w) => {
      const wStart = roundSec(Math.max(0, w.start + shiftSec));
      const wEnd = roundSec(Math.max(wStart, w.end + shiftSec));
      return { ...w, start: wStart, end: wEnd };
    });
    return { ...line, start, end, words };
  });

  return {
    ...track,
    offsetMs: Math.round((track.offsetMs + offsetMs) * 100) / 100,
    lines: shiftedLines,
  };
}
