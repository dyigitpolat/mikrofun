/**
 * Browser-direct CORS clients for LRCLIB (`lrclib.net`) and SponsorBlock (`sponsor.ajay.app`),
 * plus manual Paste-Lyrics track builder.
 *
 * Uses `Lrclib-Client` instead of `User-Agent` (browsers forbid setting `User-Agent` in `fetch`).
 */

import type {
  LookupRequest,
  LookupResult,
  LyricLine,
  LyricMatchCandidate,
  LyricMatchConfidence,
  LyricsTrack,
} from '../types/karaoke';
import {
  applyOffsetToTrack,
  interpolateLineWords,
  parseLrc,
  parseLyricsfileYaml,
} from './lrcParser';
import { cleanYouTubeTitle, coreTitle, foldToAscii, stringSimilarity } from './titleCleaner';

const LRCLIB_BASE_URL = 'https://lrclib.net';
const SPONSORBLOCK_BASE_URL = 'https://sponsor.ajay.app';
const LRCLIB_CLIENT_ID = 'karaoke-lab-web/0.1.0';

/** Fetch function signature injectable for testing. */
export type FetchLike = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;

interface SponsorBlockRawSegment {
  readonly category?: string;
  readonly segment?: readonly number[];
  readonly videoDuration?: number;
}

/** Parsed SponsorBlock `music_offtopic` intro offset and mid-song skit intervals. */
export interface SponsorBlockIntroResult {
  readonly introOffsetMs: number;
  readonly midSkits: ReadonlyArray<{ readonly start: number; readonly end: number }>;
  readonly videoDurationSec?: number;
}

/** Partial shape of an LRCLIB `/api/get` or `/api/v2/search` record. */
export interface LrclibCandidateRecord {
  readonly id?: number;
  readonly name?: string;
  readonly trackName?: string;
  readonly artistName?: string;
  readonly albumName?: string;
  readonly duration?: number;
  readonly instrumental?: boolean;
  readonly hasWordSync?: boolean;
  readonly hasSyncedLyrics?: boolean;
  readonly hasPlainLyrics?: boolean;
  readonly syncedLyrics?: string | null;
  readonly plainLyrics?: string | null;
  readonly lyricsfile?: string | null;
}

/**
 * Fetch SponsorBlock `music_offtopic` segments for a YouTube video ID to detect
 * cinematic music-video intros and mid-song skits.
 *
 * Gracefully returns `{ introOffsetMs: 0, midSkits: [] }` on 404 or network errors.
 */
export async function fetchSponsorBlockIntro(
  videoId: string,
  durationSec?: number,
  fetchFn: FetchLike = globalThis.fetch,
): Promise<SponsorBlockIntroResult> {
  if (!videoId.trim()) {
    return { introOffsetMs: 0, midSkits: [] };
  }

  const params = new URLSearchParams({
    videoID: videoId.trim(),
    categories: JSON.stringify(['music_offtopic']),
  });
  const url = `${SPONSORBLOCK_BASE_URL}/api/skipSegments?${params.toString()}`;

  try {
    const resp = await fetchFn(url, { headers: { Accept: 'application/json' } });
    if (!resp.ok) {
      return { introOffsetMs: 0, midSkits: [] };
    }
    const payload: unknown = await resp.json();
    if (!Array.isArray(payload)) {
      return { introOffsetMs: 0, midSkits: [] };
    }
    return parseSponsorBlockSegments(payload as readonly SponsorBlockRawSegment[], durationSec);
  } catch {
    return { introOffsetMs: 0, midSkits: [] };
  }
}

/**
 * Split raw SponsorBlock `music_offtopic` segments into a leading intro offset (ms)
 * and mid-song skit ranges (excluding trailing outros).
 */
export function parseSponsorBlockSegments(
  rawSegments: readonly SponsorBlockRawSegment[],
  durationSec?: number,
  introStartToleranceSec = 5.0,
): SponsorBlockIntroResult {
  const intervals: Array<{ start: number; end: number }> = [];
  let videoDurationSec: number | undefined;
  for (const seg of rawSegments) {
    if (
      videoDurationSec === undefined &&
      typeof seg.videoDuration === 'number' &&
      Number.isFinite(seg.videoDuration) &&
      seg.videoDuration > 0
    ) {
      videoDurationSec = seg.videoDuration;
    }
    if (seg.category !== 'music_offtopic' || !seg.segment || seg.segment.length !== 2) {
      continue;
    }
    const start = Number(seg.segment[0]);
    const end = Number(seg.segment[1]);
    if (Number.isFinite(start) && Number.isFinite(end) && end > start) {
      intervals.push({ start, end });
    }
  }
  intervals.sort((a, b) => a.start - b.start);

  const effectiveDur = durationSec ?? videoDurationSec;
  let introCursorEnd = 0;
  let hasIntro = false;
  const midSkits: Array<{ start: number; end: number }> = [];

  for (const seg of intervals) {
    const isLeadingIntro = !hasIntro && seg.start <= introStartToleranceSec;
    const isChainedIntro = hasIntro && seg.start <= introCursorEnd + 1.5;
    if (isLeadingIntro || isChainedIntro) {
      hasIntro = true;
      introCursorEnd = Math.max(introCursorEnd, seg.end);
    } else if (effectiveDur !== undefined && seg.end >= effectiveDur - 5.0) {
      // Trailing outro credits — do not treat as mid-song skit.
      continue;
    } else {
      midSkits.push(seg);
    }
  }

  return {
    introOffsetMs: hasIntro ? Math.round(introCursorEnd * 1000 * 100) / 100 : 0,
    midSkits,
    ...(videoDurationSec !== undefined ? { videoDurationSec } : {}),
  };
}

function computeArtistTokenOverlapBonus(hintArtist: string, recArtist: string): number {
  const hintTokens = foldToAscii(hintArtist)
    .split(' ')
    .filter((tok) => tok.length >= 3);
  const recTokens = foldToAscii(recArtist)
    .split(' ')
    .filter((tok) => tok.length >= 3);
  if (hintTokens.length === 0 || recTokens.length === 0) {
    return 0;
  }

  let matched = 0;
  for (const rt of recTokens) {
    const isMatch = hintTokens.some(
      (ht) =>
        ht === rt ||
        (Math.min(ht.length, rt.length) >= 4 && (ht.includes(rt) || rt.includes(ht))),
    );
    if (isMatch) {
      matched++;
    }
  }
  if (matched === 0) {
    return 0;
  }
  const ratio = matched / recTokens.length;
  return 0.15 + 0.1 * ratio;
}

function recordHasAnyLyrics(record: LrclibCandidateRecord): boolean {
  if (record.instrumental) {
    return false;
  }
  const hasSynced = Boolean(
    record.syncedLyrics?.trim() || record.hasSyncedLyrics || record.hasWordSync,
  );
  const hasPlain = Boolean(record.plainLyrics?.trim() || record.hasPlainLyrics);
  return hasSynced || hasPlain;
}

/**
 * Score an LRCLIB candidate record by title/artist/album similarity, synced & native
 * word-sync availability, and duration proximity.
 *
 * When `artist` is empty (title-only fallback), an optional `softArtistHint` (e.g. a
 * YouTube channel like `"Weebl's Stuff"`) awards up to `+0.25` for artist token overlap
 * without penalizing fan channels (`"Güzel Sesler"`) that share zero tokens.
 */
export function scoreLrclibCandidate(
  record: LrclibCandidateRecord,
  artist: string,
  title: string,
  durationSec?: number,
  album?: string,
  softArtistHint?: string,
): number {
  const recTitle = record.trackName ?? record.name ?? '';
  const recArtist = record.artistName ?? '';
  const recAlbum = record.albumName ?? '';

  const directTitleSim = stringSimilarity(title, recTitle);
  const titleSim = artist
    ? directTitleSim
    : Math.max(
        directTitleSim,
        recArtist ? stringSimilarity(title, `${recArtist} ${recTitle}`) : 0,
      );
  const artistSim = artist ? stringSimilarity(artist, recArtist) : 0.5;
  let score = 0.5 * titleSim + 0.3 * artistSim;

  if (!artist && softArtistHint) {
    score += computeArtistTokenOverlapBonus(softArtistHint, recArtist);
  }

  if (album) {
    score += 0.08 * stringSimilarity(album, recAlbum);
    if (recAlbum.toLowerCase().includes('video') && !album.toLowerCase().includes('video')) {
      score -= 0.04;
    }
  }

  const hasSynced = Boolean(record.syncedLyrics?.trim() || record.hasSyncedLyrics);
  const hasPlain = Boolean(record.plainLyrics?.trim() || record.hasPlainLyrics);
  if (record.instrumental || (!hasSynced && !hasPlain)) {
    score -= 0.5;
  } else if (hasSynced) {
    score += 0.15;
  } else if (hasPlain) {
    score += 0.05;
  }
  if (record.hasWordSync && !record.instrumental) {
    score += 0.05;
  }

  if (durationSec !== undefined && typeof record.duration === 'number') {
    const delta = Math.abs(record.duration - durationSec);
    if (delta <= 2.0) {
      score += 0.1;
    } else if (delta <= 10.0) {
      score += 0.05;
    } else {
      score -= Math.min(0.15, delta / 300);
    }
  }

  return Math.round(score * 100000) / 100000;
}

function normalizeSearchQuery(text: string): string {
  return text.replace(/[-–—]+/g, ' ').replace(/\s+/g, ' ').trim();
}

/** Search for the artist's song, or (`title`) for any artist's song of that name. */
type SearchScope = 'song' | 'title';

async function searchLrclibCandidates(
  endpoint: '/api/v2/search' | '/api/search',
  artist: string,
  title: string,
  scope: SearchScope,
  fetchFn: FetchLike,
): Promise<{ candidates: LrclibCandidateRecord[]; titleOnlyFallback: boolean }> {
  if (scope === 'song') {
    const structured =
      (await lrclibGetJson<LrclibCandidateRecord[]>(
        endpoint,
        { track_name: title || undefined, artist_name: artist || undefined },
        fetchFn,
      )) ?? [];
    if (structured.length > 0) {
      return { candidates: structured, titleOnlyFallback: !artist };
    }
  }

  const normTitle = normalizeSearchQuery(title);
  const normCombined = normalizeSearchQuery(`${artist} ${title}`);
  const foldedCombined = foldToAscii(normCombined);
  const foldedTitle = foldToAscii(normTitle);

  const attempts: Array<{ q: string; titleOnly: boolean }> = [];
  const seen = new Set<string>();
  const addAttempt = (q: string, titleOnly: boolean): void => {
    const trimmed = q.trim();
    if (!trimmed || seen.has(trimmed)) {
      return;
    }
    seen.add(trimmed);
    attempts.push({ q: trimmed, titleOnly });
  };

  if (scope === 'song' && artist) {
    addAttempt(normCombined, false);
    addAttempt(foldedCombined, false);
  } else {
    addAttempt(normTitle, true);
    addAttempt(foldedTitle, true);
  }

  for (const attempt of attempts) {
    const hits =
      (await lrclibGetJson<LrclibCandidateRecord[]>(endpoint, { q: attempt.q }, fetchFn)) ?? [];
    if (hits.length > 0) {
      return { candidates: hits, titleOnlyFallback: attempt.titleOnly };
    }
  }

  return { candidates: [], titleOnlyFallback: false };
}

const RETRY_DELAYS_MS = [400, 1200] as const;
const MAX_RETRY_AFTER_MS = 3000;
/** Requests that may fail for good before the rest are not worth retrying. */
const FAILURES_BEFORE_GIVING_UP = 2;

/**
 * Wrap `fetchFn` to retry when the service is busy or the connection drops. Without this a refused
 * request looks like "no such song", and the search moves on to worse guesses.
 */
function withRetries(fetchFn: FetchLike): FetchLike {
  let failures = 0;
  return async (input, init) => {
    for (let attempt = 0; ; attempt++) {
      const delayMs = failures < FAILURES_BEFORE_GIVING_UP ? RETRY_DELAYS_MS[attempt] : undefined;
      let retryAfterMs = 0;
      try {
        const response = await fetchFn(input, init);
        if (response.status !== 429 && response.status < 500) return response;
        if (delayMs === undefined) {
          failures += 1;
          return response;
        }
        retryAfterMs = Number(response.headers?.get('retry-after') ?? 0) * 1000 || 0;
      } catch (error) {
        if (delayMs === undefined) {
          failures += 1;
          throw error;
        }
      }
      await new Promise((resolve) => {
        setTimeout(resolve, Math.max(delayMs ?? 0, Math.min(retryAfterMs, MAX_RETRY_AFTER_MS)));
      });
    }
  };
}

async function lrclibGetJson<T>(
  path: string,
  params: Record<string, string | number | undefined>,
  fetchFn: FetchLike,
): Promise<T | null> {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && String(value).trim() !== '') {
      query.set(key, String(value));
    }
  }
  const qs = query.toString();
  const url = `${LRCLIB_BASE_URL}${path}${qs ? `?${qs}` : ''}`;

  const resp = await fetchFn(url, {
    headers: {
      Accept: 'application/json',
      'Lrclib-Client': LRCLIB_CLIENT_ID,
    },
  });
  if (resp.status === 404) {
    return null;
  }
  if (!resp.ok) {
    throw new Error(`LRCLIB answered HTTP ${resp.status}`);
  }
  return (await resp.json()) as T;
}

const MAX_RETURNED_CANDIDATES = 5;
const MAX_V2_HYDRATE_CANDIDATES = 4;

function recordHasSyncedContent(record: LrclibCandidateRecord): boolean {
  return (
    Boolean(record.syncedLyrics?.trim()) ||
    Boolean(record.hasWordSync && record.lyricsfile?.trim())
  );
}

function recordHasBodyContent(record: LrclibCandidateRecord): boolean {
  return (
    recordHasSyncedContent(record) ||
    Boolean(record.plainLyrics?.trim())
  );
}

function isSameArtistName(a: string, b: string): boolean {
  const fa = foldToAscii(a);
  const fb = foldToAscii(b);
  if (!fa || !fb) {
    return false;
  }
  if (fa === fb) {
    return true;
  }
  return computeArtistTokenOverlapBonus(a, b) >= 0.25 || computeArtistTokenOverlapBonus(b, a) >= 0.25;
}

function extractPreviewLines(lines: readonly LyricLine[], plainLyrics: string): string[] {
  const fromSynced = lines
    .map((ln) => ln.text.trim())
    .filter((text) => text.length > 0);
  if (fromSynced.length > 0) {
    return fromSynced.slice(0, 2);
  }
  return plainLyrics
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .slice(0, 2);
}

/** Default tolerance (seconds) before flagging a lyric-vs-video duration mismatch. */
export const LYRIC_DURATION_MISMATCH_THRESHOLD_SEC = 5.0;

/** Result of comparing a lyric track / candidate duration against a YouTube video duration. */
export interface LyricDurationCheck {
  readonly isMismatch: boolean;
  readonly deltaSec: number | null;
  readonly lyricDurationSec: number | null;
  readonly videoDurationSec: number;
  readonly reason: string | null;
}

function formatDurationMinutesSeconds(sec: number): string {
  const rounded = Math.max(0, Math.round(sec));
  const minutes = Math.floor(rounded / 60);
  const seconds = rounded % 60;
  return `${minutes}:${String(seconds).padStart(2, '0')}`;
}

/**
 * Check whether an active lyric track matches the real video duration within `thresholdSec`
 * (default `5.0 s`) and does not run past the end of the video (`> videoDurationSec + 3.0 s`).
 */
export function checkLyricsDurationMatch(
  track: LyricsTrack,
  candidateDurationSec: number | undefined,
  videoDurationSec: number,
  thresholdSec = LYRIC_DURATION_MISMATCH_THRESHOLD_SEC,
): LyricDurationCheck {
  if (!Number.isFinite(videoDurationSec) || videoDurationSec <= 0) {
    return {
      isMismatch: false,
      deltaSec: null,
      lyricDurationSec: null,
      videoDurationSec,
      reason: null,
    };
  }

  const effectiveLyricDur =
    candidateDurationSec !== undefined &&
    Number.isFinite(candidateDurationSec) &&
    candidateDurationSec > 0
      ? candidateDurationSec + (track.offsetMs > 0 ? track.offsetMs / 1000 : 0)
      : null;

  const deltaSec =
    effectiveLyricDur !== null
      ? Math.round((videoDurationSec - effectiveLyricDur) * 1000) / 1000
      : null;

  const lastLine = track.lines[track.lines.length - 1];
  const lastLineEnd = lastLine ? Math.max(lastLine.end, lastLine.start) : null;

  if (track.isSynced && lastLineEnd !== null && lastLineEnd > videoDurationSec + 3.0) {
    return {
      isMismatch: true,
      deltaSec,
      lyricDurationSec: effectiveLyricDur,
      videoDurationSec,
      reason: 'These lyrics run past the end of this song — pick another match or paste your own?',
    };
  }

  if (effectiveLyricDur !== null && Math.abs(videoDurationSec - effectiveLyricDur) > thresholdSec) {
    return {
      isMismatch: true,
      deltaSec,
      lyricDurationSec: effectiveLyricDur,
      videoDurationSec,
      reason: `These lyrics are for a ${formatDurationMinutesSeconds(effectiveLyricDur)} version, but this song is ${formatDurationMinutesSeconds(videoDurationSec)} — pick another match or paste your own?`,
    };
  }

  return {
    isMismatch: false,
    deltaSec,
    lyricDurationSec: effectiveLyricDur,
    videoDurationSec,
    reason: null,
  };
}

/**
 * Re-rank existing `LyricMatchCandidate` entries once the real video duration is known,
 * preferring versions whose duration sits within `±5 s` of `videoDurationSec` without
 * letting a completely unrelated title/artist overtake a strong match.
 */
export function rerankCandidatesForVideoDuration(
  candidates: readonly LyricMatchCandidate[],
  videoDurationSec: number,
): readonly LyricMatchCandidate[] {
  if (candidates.length <= 1 || !Number.isFinite(videoDurationSec) || videoDurationSec <= 0) {
    return candidates;
  }

  const adjusted = candidates.map((candidate, index) => {
    const effectiveDur =
      candidate.durationSec !== undefined &&
      Number.isFinite(candidate.durationSec) &&
      candidate.durationSec > 0
        ? candidate.durationSec + (candidate.track.offsetMs > 0 ? candidate.track.offsetMs / 1000 : 0)
        : null;

    const lastLine = candidate.track.lines[candidate.track.lines.length - 1];
    const lastLineEnd = lastLine ? Math.max(lastLine.end, lastLine.start) : null;

    let durationAdj = 0;
    if (candidate.track.isSynced && lastLineEnd !== null && lastLineEnd > videoDurationSec + 3.0) {
      durationAdj = -0.18;
    } else if (effectiveDur !== null) {
      const delta = Math.abs(effectiveDur - videoDurationSec);
      if (delta <= 2.0) {
        durationAdj = 0.14;
      } else if (delta <= LYRIC_DURATION_MISMATCH_THRESHOLD_SEC) {
        durationAdj = 0.1;
      } else if (delta > 8.0) {
        durationAdj = -Math.min(0.18, 0.06 + (delta - 8.0) / 120);
      }
    }

    return {
      candidate,
      index,
      adjustedScore: candidate.score + durationAdj,
    };
  });

  adjusted.sort((a, b) => b.adjustedScore - a.adjustedScore || a.index - b.index);
  return adjusted.map((entry) => entry.candidate);
}

function buildTrackFromRecord(
  record: LrclibCandidateRecord,
  sponsorBlock: SponsorBlockIntroResult,
  effectiveVideoDurationSec?: number,
  collectWarnings?: string[],
): { track: LyricsTrack; previewLines: string[] } {
  // Parse native word-synced YAML `lyricsfile` first when present, else standard LRC.
  let lines: LyricLine[] = [];
  let hasWordSync = false;
  if (record.hasWordSync && record.lyricsfile?.trim()) {
    lines = parseLyricsfileYaml(record.lyricsfile);
    hasWordSync = lines.some((ln) => ln.words.length > 0);
  }
  if (lines.length === 0 && record.syncedLyrics?.trim()) {
    lines = parseLrc(record.syncedLyrics);
    hasWordSync = lines.some((ln) => ln.words.length > 0);
  }

  // SponsorBlock intro shift guard: ONLY apply +sbIntroSec when ALL THREE hold:
  // 1. sbIntroSec > 0 && firstLine.start < sbIntroSec (not already shifted)
  // 2. Video is genuinely longer than the LRCLIB track by >= max(3.0, sbIntroSec * 0.45)
  // 3. Shifting will not push the last lyric line past effectiveVideoDurationSec + 3.0 s
  let appliedSbOffsetMs = 0;
  const firstLine = lines[0];
  const lastLine = lines[lines.length - 1];
  if (sponsorBlock.introOffsetMs > 0 && firstLine) {
    const sbIntroSec = sponsorBlock.introOffsetMs / 1000;
    const lastLineEnd = lastLine ? Math.max(lastLine.end, lastLine.start) : firstLine.start;

    if (firstLine.start >= sbIntroSec) {
      collectWarnings?.push(
        `LRCLIB timestamps already start at ${firstLine.start.toFixed(2)}s (>= SponsorBlock intro ${sbIntroSec.toFixed(2)}s); skipped SponsorBlock shift to avoid double-offsetting.`,
      );
    } else if (
      effectiveVideoDurationSec !== undefined &&
      typeof record.duration === 'number' &&
      record.duration > 0 &&
      effectiveVideoDurationSec - record.duration < Math.max(3.0, sbIntroSec * 0.45)
    ) {
      collectWarnings?.push(
        `Skipped SponsorBlock +${sbIntroSec.toFixed(1)}s intro shift because video duration (${effectiveVideoDurationSec.toFixed(1)}s) does not exceed LRCLIB track (${record.duration.toFixed(1)}s).`,
      );
    } else if (
      effectiveVideoDurationSec !== undefined &&
      lastLineEnd + sbIntroSec > effectiveVideoDurationSec + 3.0
    ) {
      collectWarnings?.push(
        `Skipped SponsorBlock +${sbIntroSec.toFixed(1)}s intro shift because shifted lyrics (${(lastLineEnd + sbIntroSec).toFixed(1)}s) would run past video end (${effectiveVideoDurationSec.toFixed(1)}s).`,
      );
    } else {
      appliedSbOffsetMs = sponsorBlock.introOffsetMs;
    }
  }

  const plainLyrics = record.plainLyrics?.trim()
    ? record.plainLyrics
    : lines.map((ln) => ln.text).join('\n');

  const baseTrack: LyricsTrack = {
    source: 'lrclib',
    ...(record.id !== undefined ? { lrclibId: record.id } : {}),
    matchedArtist: record.artistName ?? '',
    matchedTitle: record.trackName ?? record.name ?? '',
    isSynced: lines.length > 0,
    hasWordSync,
    offsetMs: 0,
    lines,
    plainLyrics,
  };

  const finalTrack =
    appliedSbOffsetMs !== 0 ? applyOffsetToTrack(baseTrack, appliedSbOffsetMs) : baseTrack;

  return {
    track: finalTrack,
    previewLines: extractPreviewLines(finalTrack.lines, finalTrack.plainLyrics),
  };
}

function durationBucket(durationSec: number | undefined): string {
  return typeof durationSec === 'number' && Number.isFinite(durationSec) && durationSec > 0
    ? String(Math.round(durationSec / 5))
    : 'na';
}

function selectRecordsForV2Hydration(
  ranked: readonly LrclibCandidateRecord[],
  limit = MAX_V2_HYDRATE_CANDIDATES,
): LrclibCandidateRecord[] {
  const chosen: LrclibCandidateRecord[] = [];
  const chosenIds = new Set<number>();
  const seenArtistTrackBucket = new Set<string>();

  // Pass 1: prefer distinct (artist, track, 5s duration bucket) entries so both competing
  // artists and distinct-length cuts (e.g. studio vs live) get hydrated.
  for (const rec of ranked) {
    if (chosen.length >= limit) break;
    if (rec.id !== undefined && chosenIds.has(rec.id)) continue;
    const key = `${foldToAscii(rec.artistName ?? '')}|${foldToAscii(rec.trackName ?? rec.name ?? '')}|${durationBucket(rec.duration)}`;
    if (seenArtistTrackBucket.has(key)) continue;
    seenArtistTrackBucket.add(key);
    if (rec.id !== undefined) chosenIds.add(rec.id);
    chosen.push(rec);
  }

  // Pass 2: fill remaining slots up to `limit` with next highest-scoring unique IDs.
  for (const rec of ranked) {
    if (chosen.length >= limit) break;
    if (rec.id !== undefined && chosenIds.has(rec.id)) continue;
    if (rec.id !== undefined) chosenIds.add(rec.id);
    chosen.push(rec);
  }

  return chosen;
}

interface ScoredCandidateRecord {
  readonly record: LrclibCandidateRecord;
  readonly score: number;
}

function buildDeduplicatedCandidates(
  scoredRecords: readonly ScoredCandidateRecord[],
  sponsorBlock: SponsorBlockIntroResult,
  effectiveVideoDurationSec?: number,
  winnerWarnings?: string[],
): LyricMatchCandidate[] {
  const result: LyricMatchCandidate[] = [];
  const seenIds = new Set<number>();
  const seenSignatures = new Set<string>();

  for (let idx = 0; idx < scoredRecords.length; idx++) {
    if (result.length >= MAX_RETURNED_CANDIDATES) break;
    const item = scoredRecords[idx];
    if (!item) continue;
    const rec = item.record;
    const id = rec.id ?? -(idx + 1);
    if (seenIds.has(id)) continue;

    const isWinner = result.length === 0;
    const { track, previewLines } = buildTrackFromRecord(
      rec,
      sponsorBlock,
      effectiveVideoDurationSec,
      isWinner ? winnerWarnings : undefined,
    );
    if (!track.isSynced && !track.plainLyrics.trim()) {
      continue;
    }

    const artistName = (rec.artistName ?? '').trim();
    const trackName = (rec.trackName ?? rec.name ?? '').trim();
    const firstPreview = previewLines[0] ?? '';
    const sig = `${foldToAscii(artistName)}|${foldToAscii(trackName)}|${foldToAscii(firstPreview)}|${durationBucket(rec.duration)}`;
    if (seenSignatures.has(sig)) {
      continue;
    }

    seenIds.add(id);
    seenSignatures.add(sig);

    result.push({
      id,
      artistName,
      trackName,
      ...(rec.albumName?.trim() ? { albumName: rec.albumName.trim() } : {}),
      ...(typeof rec.duration === 'number' ? { durationSec: rec.duration } : {}),
      isSynced: track.isSynced,
      previewLines,
      score: item.score,
      track,
    });
  }

  return result;
}

function classifyMatchConfidence(
  matchStrategy: string,
  candidates: readonly LyricMatchCandidate[],
  artist: string,
  title: string,
): LyricMatchConfidence {
  const winner = candidates[0];
  if (!winner) {
    return 'none';
  }
  if (!winner.isSynced) {
    return 'ambiguous';
  }
  if (matchStrategy === 'lrclib_get_exact') {
    return 'high';
  }

  // Without a separate artist, the title may still spell out both, as in `Barış Manço Gülpembe`.
  if (!artist && stringSimilarity(title, `${winner.artistName} ${winner.trackName}`) >= 0.9) {
    return 'high';
  }

  const titleSim = stringSimilarity(title, winner.trackName);
  const artistSim = artist ? stringSimilarity(artist, winner.artistName) : 0;
  const artistTokenBonus = artist ? computeArtistTokenOverlapBonus(artist, winner.artistName) : 0;
  const hasStrongTitle = titleSim >= 0.85;
  const hasArtistMatch = artistSim >= 0.6 || artistTokenBonus >= 0.15;

  const hasCloseCompetingArtist = candidates.slice(1).some(
    (other) =>
      other.isSynced &&
      !isSameArtistName(other.artistName, winner.artistName) &&
      winner.score - other.score <= 0.12,
  );

  return hasStrongTitle && hasArtistMatch && !hasCloseCompetingArtist ? 'high' : 'ambiguous';
}

interface SongQuery {
  readonly artist: string;
  readonly title: string;
}

interface FoundRecords {
  readonly scoredRecords: readonly ScoredCandidateRecord[];
  readonly matchStrategy: string;
  /** True when some requests failed, so "nothing found" is not a real answer. */
  readonly failed: boolean;
}

/** Readings of an artist and title worth searching for, most literal first. */
function songQueries(artist: string, title: string): readonly SongQuery[] {
  // `Eurovision 2008 Turkey: Mor ve Ötesi` names the event first, then the artist.
  const core = { artist: artist && coreTitle(artist.replace(/^.*:\s+/, '')), title: coreTitle(title) };
  const queries: SongQuery[] = [{ artist, title }, core];
  if (core.artist) {
    // Some uploads are named `Song - Artist`.
    queries.push({ artist: core.title, title: core.artist });
  }
  const seen = new Set<string>();
  return queries.filter((query) => {
    const key = `${query.artist}|${query.title}`.toLowerCase();
    return !seen.has(key) && Boolean(seen.add(key));
  });
}

/** Whether a record is plausibly the song asked for, rather than a loose text match. */
function isLikelySong(record: LrclibCandidateRecord, { artist, title }: SongQuery): boolean {
  const recordTitle = record.trackName ?? record.name ?? '';
  const recordArtist = record.artistName ?? '';
  // The title may spell out both, whether or not there is an uploader's name posing as the artist.
  const spelledOut = stringSimilarity(title, `${recordArtist} ${recordTitle}`);
  if (spelledOut >= (artist ? 0.9 : 0.75)) return true;
  if (!artist) return false;
  return (
    stringSimilarity(title, recordTitle) >= 0.7 &&
    (stringSimilarity(artist, recordArtist) >= 0.6 ||
      computeArtistTokenOverlapBonus(artist, recordArtist) >= 0.15)
  );
}

enum MatchQuality {
  None,
  /** Some loose text match. */
  Loose,
  /** The right song, but without timing. */
  UntimedSong,
  /** The right song with timed lyrics: no need to look further. */
  TimedSong,
}

function rateMatch(record: LrclibCandidateRecord | undefined, query: SongQuery): MatchQuality {
  if (!record) return MatchQuality.None;
  if (!isLikelySong(record, query)) return MatchQuality.Loose;
  return recordHasSyncedContent(record) ? MatchQuality.TimedSong : MatchQuality.UntimedSong;
}

/** A loose match that is still convincing: a distinctive title in full, at the same length. */
function isStrongCoincidence(
  candidate: LyricMatchCandidate,
  title: string,
  durationSec: number | undefined,
): boolean {
  return (
    foldToAscii(title).includes(' ') &&
    stringSimilarity(title, candidate.trackName) >= 0.9 &&
    (durationSec === undefined ||
      candidate.durationSec === undefined ||
      Math.abs(candidate.durationSec - durationSec) <= 3)
  );
}

/** Whether lyrics filed under `matched` plausibly are for the song `artist` – `title`. */
export function isSameSong(
  song: { readonly artist: string; readonly title: string },
  matched: { readonly artist: string; readonly title: string },
): boolean {
  const record = { artistName: matched.artist, trackName: matched.title };
  return songQueries(song.artist, song.title).some((reading) => isLikelySong(record, reading));
}

/** Artist and title an LRCLIB record is filed under, or `null` if it no longer exists. */
export async function fetchLyricsIdentity(
  lrclibId: number,
  fetchFn: FetchLike = globalThis.fetch,
): Promise<{ readonly artist: string; readonly title: string } | null> {
  const record = await lrclibGetJson<LrclibCandidateRecord>(
    `/api/get/${lrclibId}`,
    {},
    withRetries(fetchFn),
  );
  return record
    ? { artist: record.artistName ?? '', title: record.trackName ?? record.name ?? '' }
    : null;
}

/** Search LRCLIB for one artist/title reading, best match first. */
async function findRecords(
  { artist, title }: SongQuery,
  scope: SearchScope,
  durationSec: number | undefined,
  fetchFn: FetchLike,
  warnings: string[],
): Promise<FoundRecords> {
  let failed = false;
  let scoredRecords: ScoredCandidateRecord[] = [];
  let exactUnsyncedFallback: LrclibCandidateRecord | null = null;
  let matchStrategy = 'not_found';

  // 1. Exact signature match (`/api/get`)
  if (scope === 'song' && artist && title) {
    try {
      const exact = await lrclibGetJson<LrclibCandidateRecord>(
        '/api/get',
        {
          artist_name: artist,
          track_name: title,
          duration: durationSec !== undefined ? Math.round(durationSec) : undefined,
        },
        fetchFn,
      );
      if (exact && recordHasAnyLyrics(exact)) {
        if (recordHasSyncedContent(exact)) {
          scoredRecords = [
            {
              record: exact,
              score: scoreLrclibCandidate(exact, artist, title, durationSec),
            },
          ];
          matchStrategy = 'lrclib_get_exact';
        } else {
          exactUnsyncedFallback = exact;
        }
      }
    } catch (err: unknown) {
      failed = true;
      warnings.push(`LRCLIB /api/get failed: ${String(err)}`);
    }
  }

  // 2. Fallback to lightweight `/api/v2/search` + parallel `/api/get/{id}` hydration
  if (scoredRecords.length === 0 && (artist || title)) {
    try {
      const { candidates, titleOnlyFallback } = await searchLrclibCandidates(
        '/api/v2/search',
        artist,
        title,
        scope,
        fetchFn,
      );
      const withLyrics = candidates.filter(recordHasAnyLyrics);
      if (withLyrics.length > 0) {
        const scoringArtist = titleOnlyFallback ? '' : artist;
        const softHint = titleOnlyFallback ? artist : undefined;
        const rankedMeta = [...withLyrics]
          .map((rec) => ({
            rec,
            score: scoreLrclibCandidate(rec, scoringArtist, title, durationSec, undefined, softHint),
          }))
          .sort((a, b) => b.score - a.score);

        const toHydrate = selectRecordsForV2Hydration(
          rankedMeta.map((item) => item.rec),
          MAX_V2_HYDRATE_CANDIDATES,
        );
        const scoreById = new Map<number, number>();
        for (const item of rankedMeta) {
          if (item.rec.id !== undefined) {
            scoreById.set(item.rec.id, item.score);
          }
        }

        const hydratedResults = await Promise.all(
          toHydrate.map(async (meta): Promise<ScoredCandidateRecord | null> => {
            const metaScore =
              meta.id !== undefined
                ? (scoreById.get(meta.id) ??
                  scoreLrclibCandidate(meta, scoringArtist, title, durationSec, undefined, softHint))
                : scoreLrclibCandidate(meta, scoringArtist, title, durationSec, undefined, softHint);

            if (recordHasBodyContent(meta)) {
              return { record: meta, score: metaScore };
            }
            if (meta.id === undefined) {
              return null;
            }
            try {
              const full = await lrclibGetJson<LrclibCandidateRecord>(
                `/api/get/${meta.id}`,
                {},
                fetchFn,
              );
              if (!full || !recordHasAnyLyrics(full)) {
                return null;
              }
              const fullScore = scoreLrclibCandidate(
                full,
                scoringArtist,
                title,
                durationSec,
                undefined,
                softHint,
              );
              return { record: full, score: fullScore };
            } catch {
              return null;
            }
          }),
        );

        const validHydrated = hydratedResults
          .filter((item): item is ScoredCandidateRecord => item !== null)
          .sort((a, b) => b.score - a.score);

        const topHydrated = validHydrated[0];
        if (
          topHydrated &&
          (!exactUnsyncedFallback || recordHasSyncedContent(topHydrated.record))
        ) {
          scoredRecords = validHydrated;
          matchStrategy = 'lrclib_v2_search';
        }
      }
    } catch (err: unknown) {
      failed = true;
      warnings.push(`LRCLIB /api/v2/search failed: ${String(err)}`);
    }
  }

  // 3. Fallback to `/api/search` (v1 — already includes syncedLyrics & plainLyrics)
  if (scoredRecords.length === 0 && !exactUnsyncedFallback && (artist || title)) {
    try {
      const { candidates, titleOnlyFallback } = await searchLrclibCandidates(
        '/api/search',
        artist,
        title,
        scope,
        fetchFn,
      );
      const withLyrics = candidates.filter(recordHasAnyLyrics);
      if (withLyrics.length > 0) {
        const scoringArtist = titleOnlyFallback ? '' : artist;
        const softHint = titleOnlyFallback ? artist : undefined;
        scoredRecords = [...withLyrics]
          .map((rec) => ({
            record: rec,
            score: scoreLrclibCandidate(rec, scoringArtist, title, durationSec, undefined, softHint),
          }))
          .sort((a, b) => b.score - a.score);
        if (scoredRecords.length > 0) {
          matchStrategy = 'lrclib_v1_search';
        }
      }
    } catch (err: unknown) {
      failed = true;
      warnings.push(`LRCLIB /api/search failed: ${String(err)}`);
    }
  }

  if (scoredRecords.length === 0 && exactUnsyncedFallback) {
    scoredRecords = [
      {
        record: exactUnsyncedFallback,
        score: scoreLrclibCandidate(exactUnsyncedFallback, artist, title, durationSec),
      },
    ];
    matchStrategy = 'lrclib_get_exact';
  }

  return { scoredRecords, matchStrategy, failed };
}

/**
 * Look up synced lyrics on LRCLIB (`/api/get` -> `/api/v2/search` -> `/api/search`)
 * and optionally fetch SponsorBlock `music_offtopic` intro offsets in parallel.
 *
 * Returns up to 5 deduplicated, ranked lyric-bearing `candidates` plus an honest
 * `confidence` rating (`'high' | 'ambiguous' | 'none'`) so the UI can ask the user
 * to confirm or pick a better version whenever a match is uncertain.
 *
 * Applies the **SponsorBlock double-shift guard**:
 * Crowd-sourced LRCLIB records for official music videos sometimes already bake the
 * MV intro into timestamps (e.g. first line at `35.99 s >= 23.09 s` SponsorBlock intro),
 * while other records attach unshifted album timestamps (`5.82 s < 74.94 s`) to an MV
 * duration. Skipping the shift whenever `firstLineSec >= sbIntroSec` avoids double-offsetting.
 */
export async function lookupLyrics(
  req: LookupRequest,
  fetchFn: FetchLike = globalThis.fetch,
): Promise<LookupResult> {
  const startMs = performance.now();
  const warnings: string[] = [];

  let artist = (req.artist ?? '').trim();
  let title = (req.title ?? '').trim();
  if ((!artist || !title) && req.youtubeTitle) {
    const cleaned = cleanYouTubeTitle(req.youtubeTitle, req.youtubeChannel);
    artist = artist || cleaned.artist;
    title = title || cleaned.title;
  }

  const sbPromise: Promise<SponsorBlockIntroResult> = req.youtubeVideoId
    ? fetchSponsorBlockIntro(req.youtubeVideoId, req.durationSec, fetchFn)
    : Promise.resolve({ introOffsetMs: 0, midSkits: [] });

  // Try the song as named first, then progressively simpler readings of a cluttered title.
  const service = withRetries(fetchFn);
  let found: FoundRecords = { scoredRecords: [], matchStrategy: 'not_found', failed: false };
  let foundQuality = MatchQuality.None as MatchQuality;
  let query: SongQuery = { artist, title };
  let failed = false;
  const consider = async (candidate: SongQuery, scope: SearchScope): Promise<void> => {
    const result = await findRecords(candidate, scope, req.durationSec, service, warnings);
    failed ||= result.failed;
    const quality = rateMatch(result.scoredRecords[0]?.record, candidate);
    if (quality > foundQuality) {
      found = result;
      foundQuality = quality;
      query = candidate;
    }
  };
  const readings = songQueries(artist, title);
  for (const reading of readings) {
    await consider(reading, 'song');
    if (foundQuality === MatchQuality.TimedSong) break;
  }
  // Another artist's song of the same name is a last resort, and only after a complete search: a
  // busy service must not make the wrong song look like the best there is.
  if (artist && foundQuality < MatchQuality.UntimedSong && !failed) {
    for (const reading of readings.slice(0, 2)) {
      await consider(reading, 'title');
      if (foundQuality >= MatchQuality.Loose) break;
    }
  }
  const { scoredRecords, matchStrategy } = found;

  const sponsorBlock = await sbPromise;
  if (sponsorBlock.midSkits.length > 0) {
    warnings.push(
      `SponsorBlock detected ${sponsorBlock.midSkits.length} mid-song non-music skit(s); prefer full-stem alignment.`,
    );
  }

  const effectiveVideoDurationSec = req.durationSec ?? sponsorBlock.videoDurationSec;

  const finalCandidates = buildDeduplicatedCandidates(
    scoredRecords,
    sponsorBlock,
    effectiveVideoDurationSec,
    warnings,
  );
  const winner = finalCandidates[0];
  // Too uncertain to put on stage unasked: offer the choices, but show no lyrics until one is picked.
  const isGuess =
    winner !== undefined &&
    foundQuality === MatchQuality.Loose &&
    !isStrongCoincidence(winner, query.title, effectiveVideoDurationSec);

  if (!winner || isGuess) {
    return {
      track: {
        source: 'none',
        isSynced: false,
        hasWordSync: false,
        offsetMs: sponsorBlock.introOffsetMs,
        lines: [],
        plainLyrics: '',
      },
      matchStrategy,
      confidence: winner ? 'ambiguous' : 'none',
      candidates: finalCandidates,
      ...(failed ? { incomplete: true } : {}),
      sponsorBlockIntroOffsetMs: sponsorBlock.introOffsetMs,
      hasMidSongSkits: sponsorBlock.midSkits.length > 0,
      latencyMs: Math.round(performance.now() - startMs),
      warnings: warnings.length > 0 ? warnings : ['No matching lyrics found on LRCLIB.'],
    };
  }

  const durationDeltaSec =
    effectiveVideoDurationSec !== undefined && winner.durationSec !== undefined
      ? Math.round((effectiveVideoDurationSec - winner.durationSec) * 1000) / 1000
      : undefined;

  if (durationDeltaSec !== undefined && Math.abs(durationDeltaSec) > 2.5) {
    warnings.push(
      `Duration delta is ${durationDeltaSec > 0 ? '+' : ''}${durationDeltaSec.toFixed(2)}s; video may have an intro or alternate edit.`,
    );
  }

  let confidence = classifyMatchConfidence(
    matchStrategy,
    finalCandidates,
    query.artist,
    query.title,
  );
  if (
    confidence === 'high' &&
    effectiveVideoDurationSec !== undefined &&
    checkLyricsDurationMatch(winner.track, winner.durationSec, effectiveVideoDurationSec).isMismatch
  ) {
    confidence = 'ambiguous';
  }

  return {
    track: winner.track,
    matchStrategy,
    confidence,
    candidates: finalCandidates,
    sponsorBlockIntroOffsetMs: sponsorBlock.introOffsetMs,
    hasMidSongSkits: sponsorBlock.midSkits.length > 0,
    ...(durationDeltaSec !== undefined ? { durationDeltaSec } : {}),
    latencyMs: Math.round(performance.now() - startMs),
    warnings,
  };
}

/**
 * Create a `LyricsTrack` from user-pasted LRC or plain text.
 *
 * - If LRC timestamps are detected (`[mm:ss.xx]`), parses them into a synced track.
 * - If plain unsynced text is pasted, evenly paces lines across `[0, durationSec]` with
 *   interpolated word spans while marking `isSynced: false` so the UI knows timing is approximate.
 */
export function createManualLyricsTrack(rawTextOrLrc: string, durationSec: number): LyricsTrack {
  const trimmed = rawTextOrLrc.trim();
  if (!trimmed) {
    return {
      source: 'user-pasted',
      isSynced: false,
      hasWordSync: false,
      offsetMs: 0,
      lines: [],
      plainLyrics: '',
    };
  }

  if (/\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]/.test(trimmed)) {
    const parsed = parseLrc(trimmed);
    const hasWordSync = parsed.some((ln) => ln.words.length > 0);
    return {
      source: 'user-pasted',
      isSynced: parsed.length > 0,
      hasWordSync,
      offsetMs: 0,
      lines: parsed,
      plainLyrics: parsed.map((ln) => ln.text).join('\n'),
    };
  }

  const rawLines = trimmed
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  const safeDuration = Math.max(durationSec, rawLines.length * 2.5, 10);
  const step = safeDuration / Math.max(1, rawLines.length);

  const lines: LyricLine[] = rawLines.map((text, idx) =>
    interpolateLineWords({
      start: Math.round(idx * step * 1000) / 1000,
      end: Math.round((idx + 1) * step * 1000) / 1000,
      text,
      words: [],
    }),
  );

  return {
    source: 'user-pasted',
    isSynced: false,
    hasWordSync: false,
    offsetMs: 0,
    lines,
    plainLyrics: rawLines.join('\n'),
  };
}
