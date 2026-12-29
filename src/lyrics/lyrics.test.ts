import { describe, expect, it } from 'vitest';
import type { LyricLine, LyricMatchCandidate, LyricsTrack } from '../types/karaoke';
import {
  LYRIC_DURATION_MISMATCH_THRESHOLD_SEC,
  MMS_FA_BLANK_ID,
  MMS_FA_EMISSION_VOCAB_SIZE,
  MMS_FA_STAR_ID,
  MMS_FA_VOCAB,
  alignPreparedLinesWithCtc,
  alignWordsWithCtc,
  applyOffsetToTrack,
  autoSyncPlainLyricsToVocals,
  checkLyricsDurationMatch,
  cleanYouTubeTitle,
  computeVocalActivityMask,
  containsJapaneseScript,
  containsKanji,
  createManualLyricsTrack,
  detectLyricsDrift,
  detectScriptLanguageHint,
  detectVocalSpans,
  enrichLyricsTrackWithJapaneseRomaji,
  extractCleanLinesForCtc,
  findFirstVocalOnsetSec,
  foldToAscii,
  interpolateLineWords,
  kanaToRomaji,
  lookupLyrics,
  parseLrc,
  parseLyricsfileYaml,
  parseSponsorBlockSegments,
  planAudioChunks,
  prepareLyricsLinesForCtc,
  rerankCandidatesForVideoDuration,
  romanizeForCtc,
  romanizeJapaneseText,
  scoreLrclibCandidate,
  shouldApplyAutoDriftShift,
  stitchChunkLogProbs,
  stringSimilarity,
  viterbiCtcAlign,
  type FetchLike,
} from './index';

function synthesizeBursts(
  durationSec: number,
  bursts: ReadonlyArray<readonly [number, number]>,
  bleedDbBelowVocal?: number,
): Float32Array {
  const sr = 16000;
  const n = Math.round(durationSec * sr);
  const samples = new Float32Array(n);
  const vocalAmp = 0.6;
  const bleedAmp =
    bleedDbBelowVocal !== undefined ? vocalAmp * Math.pow(10, -bleedDbBelowVocal / 20) : 0;

  if (bleedAmp > 0) {
    const bleedOmega = (2 * Math.PI * 110) / sr;
    for (let i = 0; i < n; i++) {
      samples[i] = bleedAmp * Math.sin(bleedOmega * i);
    }
  }

  const vocalOmega = (2 * Math.PI * 330) / sr;
  for (const [startSec, endSec] of bursts) {
    const i0 = Math.max(0, Math.round(startSec * sr));
    const i1 = Math.min(n, Math.round(endSec * sr));
    for (let i = i0; i < i1; i++) {
      samples[i] = (samples[i] ?? 0) + vocalAmp * Math.sin(vocalOmega * i);
    }
  }
  return samples;
}

function makeMockResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('titleCleaner', () => {
  it('cleans noisy YouTube titles, ft./feat., pipes, - Topic, and VEVO channels', () => {
    expect(
      cleanYouTubeTitle(
        'Queen - Bohemian Rhapsody (Official Video Remastered) [4K] (Lyrics)',
        'Queen Official',
      ),
    ).toEqual({ artist: 'Queen', title: 'Bohemian Rhapsody' });

    expect(
      cleanYouTubeTitle('Blinding Lights (feat. Rosalía) [Official Audio]', 'The Weeknd - Topic'),
    ).toEqual({ artist: 'The Weeknd', title: 'Blinding Lights' });

    expect(
      cleanYouTubeTitle(
        'Daft Punk - Get Lucky ft. Pharrell Williams | Official Music Video',
        'DaftPunkVEVO',
      ),
    ).toEqual({ artist: 'Daft Punk', title: 'Get Lucky' });

    expect(cleanYouTubeTitle('Altın Gün: Goca Dünya [HD]')).toEqual({
      artist: 'Altın Gün',
      title: 'Goca Dünya',
    });

    // Unspaced / half-spaced Artist-Title dashes (e.g. Turkish YouTube uploads on fan channels)
    expect(
      cleanYouTubeTitle('İbrahim Tatlıses-Eşarbını Yan Bağlama', 'Güzel Sesler'),
    ).toEqual({
      artist: 'İbrahim Tatlıses',
      title: 'Eşarbını Yan Bağlama',
    });
    expect(cleanYouTubeTitle('Tarkan-Şımarık', 'Fan Channel')).toEqual({
      artist: 'Tarkan',
      title: 'Şımarık',
    });
    expect(cleanYouTubeTitle('Sezen Aksu -Gülümse', 'Fan Channel')).toEqual({
      artist: 'Sezen Aksu',
      title: 'Gülümse',
    });

    // Common hyphenated words must NOT false-split into Artist / Title
    expect(cleanYouTubeTitle('Spider-Man', 'Soundtrack Channel')).toEqual({
      artist: 'Soundtrack Channel',
      title: 'Spider-Man',
    });
    expect(cleanYouTubeTitle('Spider-Man Theme', 'Soundtrack Channel')).toEqual({
      artist: 'Soundtrack Channel',
      title: 'Spider-Man Theme',
    });
    expect(cleanYouTubeTitle('K-Pop', 'DJ Mix')).toEqual({
      artist: 'DJ Mix',
      title: 'K-Pop',
    });
    expect(cleanYouTubeTitle('T-Shirt', 'Migos')).toEqual({
      artist: 'Migos',
      title: 'T-Shirt',
    });
    expect(cleanYouTubeTitle('Anti-Hero', 'Taylor Swift')).toEqual({
      artist: 'Taylor Swift',
      title: 'Anti-Hero',
    });
  });

  it('folds Turkish and German diacritics accurately for similarity ranking', () => {
    expect(foldToAscii('Altın Gün — Goca Dünya')).toBe('altin gun goca dunya');
    expect(foldToAscii('İstanbul Şımarık')).toBe('istanbul simarik');
    expect(foldToAscii('Fußabdrücke')).toBe('fussabdrucke');

    expect(stringSimilarity('Altin Gun', 'Altın Gün')).toBe(1);
    expect(stringSimilarity('Goca Dunya', 'Goca Dünya')).toBe(1);
    expect(stringSimilarity('나는 반딧불', '나는 반딧불')).toBe(1);
  });
});

describe('lrcParser', () => {
  it('parses compressed multi-timestamp LRC, [offset:], and ELRC inline word tags', () => {
    const raw = `
      [ti:Demo Song]
      [offset:500]
      [00:10.50][00:40.50]Repeated chorus line
      [00:15.00]<00:15.00>Hello <00:15.60>world <00:16.20>
    `;
    const lines = parseLrc(raw);
    expect(lines).toHaveLength(3);
    expect(lines[0]?.start).toBeCloseTo(10.0, 3);
    expect(lines[0]?.text).toBe('Repeated chorus line');

    expect(lines[1]?.start).toBeCloseTo(14.5, 3);
    expect(lines[1]?.words.map((w) => w.word)).toEqual(['Hello', 'world']);
    expect(lines[1]?.words[0]?.start).toBeCloseTo(14.5, 3);
    expect(lines[1]?.words[0]?.end).toBeCloseTo(15.1, 3);
    expect(lines[1]?.words[1]?.start).toBeCloseTo(15.1, 3);
    expect(lines[1]?.words[1]?.end).toBeCloseTo(15.7, 3);
    expect(lines[2]?.start).toBeCloseTo(40.0, 3);
  });

  it('parses LRCLIB v2 YAML lyricsfile word-by-word sync cleanly', () => {
    const yaml = `version: '1.0'
metadata:
  title: Blinding Lights
  artist: The Weeknd
lines:
- text: I've been tryna call
  start_ms: 27100
  end_ms: 28500
  words:
  - text: 'I''ve '
    start_ms: 27139
  - text: 'been '
    start_ms: 27528
  - text: call
    start_ms: 28130
`;
    const lines = parseLyricsfileYaml(yaml);
    expect(lines).toHaveLength(1);
    expect(lines[0]?.words.map((w) => w.word)).toEqual(["I've", 'been', 'call']);
    expect(lines[0]?.words[0]?.start).toBeCloseTo(27.139, 3);
    expect(lines[0]?.words[0]?.end).toBeCloseTo(27.528, 3);
    expect(lines[0]?.words[2]?.end).toBeCloseTo(28.5, 3);
  });

  it('interpolates proportional word timings and shifts tracks immutably', () => {
    const line: LyricLine = { start: 10, end: 13, text: 'Hey gidi koca dünya', words: [] };
    const withWords = interpolateLineWords(line);
    expect(withWords.words).toHaveLength(4);
    expect(withWords.words[0]?.start).toBeCloseTo(10, 3);
    expect(withWords.words[3]?.end).toBeCloseTo(13, 3);

    const track: LyricsTrack = {
      source: 'lrclib',
      isSynced: true,
      hasWordSync: true,
      offsetMs: 0,
      lines: [withWords],
      plainLyrics: line.text,
    };
    const shifted = applyOffsetToTrack(track, 500);
    expect(track.lines[0]?.start).toBe(10); // original untouched
    expect(shifted.offsetMs).toBe(500);
    expect(shifted.lines[0]?.start).toBeCloseTo(10.5, 3);
    expect(shifted.lines[0]?.words[0]?.start).toBeCloseTo(10.5, 3);
  });
});

describe('lrclibClient & SponsorBlock guard', () => {
  it('splits SponsorBlock intro, mid-song skits, and outro segments', () => {
    const sb = parseSponsorBlockSegments(
      [
        { category: 'music_offtopic', segment: [0, 24.5] },
        { category: 'music_offtopic', segment: [110, 128] },
        { category: 'music_offtopic', segment: [235, 250] },
        { category: 'sponsor', segment: [50, 60] },
      ],
      250,
    );
    expect(sb.introOffsetMs).toBe(24500);
    expect(sb.midSkits).toEqual([{ start: 110, end: 128 }]);
  });

  it('enforces SponsorBlock double-shift guard on pre-shifted MV vs unshifted album LRC', async () => {
    // Case A: LRCLIB already starts at 35.99s (>= 23.09s SB intro) -> MUST NOT double-shift!
    const mockPreShiftedFetch: FetchLike = async (input) => {
      const url = String(input);
      if (url.includes('sponsor.ajay.app')) {
        return makeMockResponse(200, [{ category: 'music_offtopic', segment: [0, 23.093] }]);
      }
      if (url.includes('/api/get')) {
        return makeMockResponse(200, {
          id: 3762545,
          trackName: 'Blinding Lights',
          artistName: 'The Weeknd',
          duration: 263,
          syncedLyrics: '[00:35.99] Yeah\n[00:49.90] I been tryna call',
          plainLyrics: 'Yeah\nI been tryna call',
        });
      }
      return makeMockResponse(404, {});
    };

    const resA = await lookupLyrics(
      {
        youtubeTitle: 'The Weeknd - Blinding Lights (Official Video)',
        youtubeVideoId: '4NRXx6U8ABQ',
        durationSec: 263,
      },
      mockPreShiftedFetch,
    );
    expect(resA.sponsorBlockIntroOffsetMs).toBeCloseTo(23093, 0);
    expect(resA.track.offsetMs).toBe(0);
    expect(resA.track.lines[0]?.start).toBeCloseTo(35.99, 2);
    expect(resA.warnings.some((w) => w.includes('double-offsetting'))).toBe(true);

    // Case B: Album track (295 s) starts at 5.82 s on 367 s MV with 74.94 s SB intro -> MUST apply +74941 ms shift!
    const mockUnshiftedFetch: FetchLike = async (input) => {
      const url = String(input);
      if (url.includes('sponsor.ajay.app')) {
        return makeMockResponse(200, [{ category: 'music_offtopic', segment: [0, 74.941] }]);
      }
      if (url.includes('/api/get')) {
        return makeMockResponse(200, {
          id: 4737809,
          trackName: 'Hello',
          artistName: 'Adele',
          duration: 295,
          syncedLyrics: "[00:05.82] Hello, it's me\n[00:11.47] I was wondering",
          plainLyrics: "Hello, it's me\nI was wondering",
        });
      }
      return makeMockResponse(404, {});
    };

    const resB = await lookupLyrics(
      {
        artist: 'Adele',
        title: 'Hello',
        youtubeVideoId: 'YQHsXMglC9A',
        durationSec: 367,
      },
      mockUnshiftedFetch,
    );
    expect(resB.track.offsetMs).toBeCloseTo(74941, 0);
    expect(resB.track.lines[0]?.start).toBeCloseTo(80.761, 2);
  });

  it('rejects spurious SponsorBlock intro shift on Adana Merkez (yiOl97ljsLY) and applies legitimate MV intro shift', async () => {
    // Regression: yiOl97ljsLY (Adana Merkez) — SponsorBlock flags 0..15.992 s spoken intro,
    // videoDuration=110.521, while LRCLIB (duration 111.0) ALREADY includes the spoken intro at 0:00.74!
    const mockAdanaFetch: FetchLike = async (input) => {
      const url = String(input);
      if (url.includes('sponsor.ajay.app')) {
        return makeMockResponse(200, [
          { category: 'music_offtopic', segment: [0, 15.992], videoDuration: 110.521 },
        ]);
      }
      if (url.includes('/api/get')) {
        return makeMockResponse(200, {
          id: 901234,
          trackName: 'Adana Merkez',
          artistName: 'İsyan Tetick',
          duration: 111.0,
          syncedLyrics:
            '[00:00.74](Mesele çakal olmakta değil yeğen)\n[00:17.20]Adana merkez patlıyor herkes\n[01:45.00]Yükselen Sesler Records',
          plainLyrics: '(Mesele çakal olmakta değil yeğen)\nAdana merkez patlıyor herkes',
        });
      }
      return makeMockResponse(404, {});
    };

    const adanaRes = await lookupLyrics(
      {
        artist: 'İsyan Tetick',
        title: 'Adana Merkez',
        youtubeVideoId: 'yiOl97ljsLY',
      },
      mockAdanaFetch,
    );
    expect(adanaRes.track.offsetMs).toBe(0);
    expect(adanaRes.track.lines[0]?.start).toBeCloseTo(0.74, 2);
    expect(adanaRes.confidence).toBe('high');

    // Positive case: real MV with extra 15 s skit (videoDuration=225, LRCLIB duration=210, sb=[0,15]) -> +15000 ms applied!
    const mockRealMvFetch: FetchLike = async (input) => {
      const url = String(input);
      if (url.includes('sponsor.ajay.app')) {
        return makeMockResponse(200, [
          { category: 'music_offtopic', segment: [0, 15.0], videoDuration: 225 },
        ]);
      }
      if (url.includes('/api/get')) {
        return makeMockResponse(200, {
          id: 901235,
          trackName: 'Demo Hit',
          artistName: 'Demo Band',
          duration: 210,
          syncedLyrics: '[00:04.00]First verse line\n[03:20.00]Final chorus line',
          plainLyrics: 'First verse line\nFinal chorus line',
        });
      }
      return makeMockResponse(404, {});
    };

    const mvRes = await lookupLyrics(
      {
        artist: 'Demo Band',
        title: 'Demo Hit',
        youtubeVideoId: 'REALMV12345',
      },
      mockRealMvFetch,
    );
    expect(mvRes.track.offsetMs).toBeCloseTo(15000, 0);
    expect(mvRes.track.lines[0]?.start).toBeCloseTo(19.0, 2);
    expect(mvRes.confidence).toBe('high');
  });

  it('detects >5 s lyric-vs-video duration mismatches, preserves distinct-length cuts, and re-ranks candidates for video duration', () => {
    expect(LYRIC_DURATION_MISMATCH_THRESHOLD_SEC).toBe(5.0);

    const studioTrack: LyricsTrack = {
      source: 'lrclib',
      lrclibId: 11,
      isSynced: true,
      hasWordSync: false,
      offsetMs: 0,
      lines: [
        { start: 10, end: 15, text: 'Line one', words: [] },
        { start: 200, end: 210, text: 'Last studio line', words: [] },
      ],
      plainLyrics: 'Line one\nLast studio line',
    };

    // <= 5 s delta -> ok
    const okCheck = checkLyricsDurationMatch(studioTrack, 215, 219);
    expect(okCheck.isMismatch).toBe(false);
    expect(okCheck.reason).toBeNull();

    // > 5 s delta (3:35 lyric vs 4:12 video) -> mismatch with formatted M:SS copy
    const mismatchCheck = checkLyricsDurationMatch(studioTrack, 215, 252);
    expect(mismatchCheck.isMismatch).toBe(true);
    expect(mismatchCheck.reason).toBe(
      'These lyrics are for a 3:35 version, but this song is 4:12 — pick another match or paste your own?',
    );

    // Synced lyrics running past end of video (> videoDuration + 3 s) -> mismatch
    const overflowCheck = checkLyricsDurationMatch(studioTrack, 180, 180);
    expect(overflowCheck.isMismatch).toBe(true);
    expect(overflowCheck.reason).toBe(
      'These lyrics run past the end of this song — pick another match or paste your own?',
    );

    // Re-ranking prefers 3:35 studio over 4:12 live when video is 3:36 (without letting unrelated song overtake)
    const liveTrack: LyricsTrack = {
      ...studioTrack,
      lrclibId: 12,
      lines: [
        { start: 12, end: 17, text: 'Line one', words: [] },
        { start: 240, end: 248, text: 'Last live line', words: [] },
      ],
    };
    const candidates: LyricMatchCandidate[] = [
      {
        id: 12,
        artistName: 'Demo Band',
        trackName: 'Demo Hit',
        durationSec: 252, // 4:12 live (listed first)
        isSynced: true,
        previewLines: ['Line one'],
        score: 0.92,
        track: liveTrack,
      },
      {
        id: 11,
        artistName: 'Demo Band',
        trackName: 'Demo Hit',
        durationSec: 215, // 3:35 studio
        isSynced: true,
        previewLines: ['Line one'],
        score: 0.9,
        track: studioTrack,
      },
      {
        id: 99,
        artistName: 'Random Unrelated',
        trackName: 'Other Song',
        durationSec: 216, // exact duration match, but poor title/artist score
        isSynced: true,
        previewLines: ['Unrelated'],
        score: 0.4,
        track: studioTrack,
      },
    ];

    const reranked = rerankCandidatesForVideoDuration(candidates, 216);
    expect(reranked[0]?.id).toBe(11); // 3:35 studio wins!
    expect(reranked[2]?.id).toBe(99); // unrelated song stays last!
  });

  it('builds manual pasted lyrics tracks for both LRC and plain text', () => {
    const lrcTrack = createManualLyricsTrack('[00:02.00]Line one\n[00:06.00]Line two', 30);
    expect(lrcTrack.source).toBe('user-pasted');
    expect(lrcTrack.isSynced).toBe(true);
    expect(lrcTrack.lines).toHaveLength(2);

    const plainTrack = createManualLyricsTrack('Line one\nLine two\nLine three', 30);
    expect(plainTrack.source).toBe('user-pasted');
    expect(plainTrack.isSynced).toBe(false);
    expect(plainTrack.lines).toHaveLength(3);
    expect(plainTrack.lines[0]?.words.length).toBeGreaterThan(0);
  });

  it('rescues fan-channel queries via dash-normalized title-only and ASCII-folded LRCLIB fallbacks', async () => {
    const requestedQueries: string[] = [];

    // Case 1: Fan channel poisons "artist + title" (no dash in raw title), title-only q rescues it.
    const mockFanChannelFetch: FetchLike = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/v2/search') {
        const q = url.searchParams.get('q') ?? '';
        if (q) requestedQueries.push(q);
        if (q === 'İbrahim Tatlıses Eşarbını Yan Bağlama') {
          return makeMockResponse(200, [
            {
              id: 33894114,
              trackName: 'Eşarbını Yan Bağlama',
              artistName: 'İbrahim Tatlıses',
              duration: 265,
              hasSyncedLyrics: true,
            },
            {
              id: 999999,
              trackName: 'Unrelated Song',
              artistName: 'Güzel Sesler',
              duration: 200,
              hasSyncedLyrics: false,
            },
          ]);
        }
        return makeMockResponse(200, []);
      }
      if (url.pathname === '/api/get/33894114') {
        return makeMockResponse(200, {
          id: 33894114,
          trackName: 'Eşarbını Yan Bağlama',
          artistName: 'İbrahim Tatlıses',
          duration: 265,
          syncedLyrics: '[00:18.40]Eşarbını yan bağlama\n[00:22.10]Ben gidiyom sen ağlama',
          plainLyrics: 'Eşarbını yan bağlama\nBen gidiyom sen ağlama',
        });
      }
      return makeMockResponse(404, {});
    };

    const res1 = await lookupLyrics(
      {
        youtubeTitle: 'İbrahim Tatlıses Eşarbını Yan Bağlama',
        youtubeChannel: 'Güzel Sesler',
        durationSec: 265,
      },
      mockFanChannelFetch,
    );
    expect(res1.track.isSynced).toBe(true);
    expect(res1.track.lrclibId).toBe(33894114);
    expect(res1.track.lines).toHaveLength(2);
    expect(requestedQueries).toContain('Güzel Sesler İbrahim Tatlıses Eşarbını Yan Bağlama');
    expect(requestedQueries).toContain('İbrahim Tatlıses Eşarbını Yan Bağlama');

    // Case 2: Diacritic search returns 0 hits, ASCII-folded title-only q rescues it.
    const mockAsciiFallbackFetch: FetchLike = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/v2/search') {
        const q = url.searchParams.get('q') ?? '';
        if (q === 'ibrahim tatlises esarbini yan baglama') {
          return makeMockResponse(200, [
            {
              id: 33894114,
              trackName: 'Eşarbını Yan Bağlama',
              artistName: 'İbrahim Tatlıses',
              duration: 265,
              hasSyncedLyrics: true,
            },
          ]);
        }
        return makeMockResponse(200, []);
      }
      if (url.pathname === '/api/get/33894114') {
        return makeMockResponse(200, {
          id: 33894114,
          trackName: 'Eşarbını Yan Bağlama',
          artistName: 'İbrahim Tatlıses',
          duration: 265,
          syncedLyrics: '[00:18.40]Eşarbını yan bağlama',
          plainLyrics: 'Eşarbını yan bağlama',
        });
      }
      return makeMockResponse(404, {});
    };

    const res2 = await lookupLyrics(
      {
        artist: 'Güzel Sesler',
        title: 'İbrahim Tatlıses-Eşarbını Yan Bağlama',
        durationSec: 265,
      },
      mockAsciiFallbackFetch,
    );
    expect(res2.track.isSynced).toBe(true);
    expect(res2.track.lrclibId).toBe(33894114);
    expect(res2.track.lines[0]?.text).toBe('Eşarbını yan bağlama');
  });

  it("prefers matching artist token ('Weebl' via 'Weebl's Stuff') over cover ('Chocolate Hairspray') and empty/instrumental ('Dirty Three')", async () => {
    // Direct scoring assertions: empty/instrumental heavily penalized, soft artist overlap wins.
    const dirtyThreeScore = scoreLrclibCandidate(
      {
        id: 1001,
        trackName: 'Amazing Horse',
        artistName: 'Dirty Three',
        duration: 140,
        instrumental: true,
        hasSyncedLyrics: false,
        hasPlainLyrics: false,
      },
      '',
      'Amazing Horse',
      140,
      undefined,
      "Weebl's Stuff",
    );
    const chocolateScore = scoreLrclibCandidate(
      {
        id: 1002,
        trackName: 'Amazing Horse',
        artistName: 'Chocolate Hairspray',
        duration: 140,
        hasSyncedLyrics: true,
      },
      '',
      'Amazing Horse',
      140,
      undefined,
      "Weebl's Stuff",
    );
    const weeblScore = scoreLrclibCandidate(
      {
        id: 14525056,
        trackName: 'Amazing Horse',
        artistName: 'Weebl',
        duration: 140,
        hasSyncedLyrics: true,
      },
      '',
      'Amazing Horse',
      140,
      undefined,
      "Weebl's Stuff",
    );
    expect(weeblScore).toBeGreaterThan(chocolateScore + 0.2);
    expect(chocolateScore).toBeGreaterThan(dirtyThreeScore + 0.5);

    // End-to-end lookupLyrics with title-only fallback where Chocolate Hairspray & Dirty Three come first in array order.
    const mockAmazingHorseFetch: FetchLike = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/v2/search') {
        const q = url.searchParams.get('q') ?? '';
        if (q === 'Amazing Horse') {
          return makeMockResponse(200, [
            {
              id: 1001,
              trackName: 'Amazing Horse',
              artistName: 'Dirty Three',
              duration: 140,
              instrumental: true,
              hasSyncedLyrics: false,
              hasPlainLyrics: false,
            },
            {
              id: 1002,
              trackName: 'Amazing Horse',
              artistName: 'Chocolate Hairspray',
              duration: 140,
              hasSyncedLyrics: true,
            },
            {
              id: 14525056,
              trackName: 'Amazing Horse',
              artistName: 'Weebl',
              duration: 140,
              hasSyncedLyrics: true,
            },
          ]);
        }
        return makeMockResponse(200, []);
      }
      if (url.pathname === '/api/get/14525056') {
        return makeMockResponse(200, {
          id: 14525056,
          trackName: 'Amazing Horse',
          artistName: 'Weebl',
          duration: 140,
          syncedLyrics: '[00:06.08]Look at my horse, my horse is amazing',
          plainLyrics: 'Look at my horse, my horse is amazing',
        });
      }
      return makeMockResponse(404, {});
    };

    const res = await lookupLyrics(
      {
        youtubeTitle: 'Amazing Horse (clean)',
        youtubeChannel: "Weebl's Stuff",
        durationSec: 140,
      },
      mockAmazingHorseFetch,
    );
    expect(res.track.isSynced).toBe(true);
    expect(res.track.lrclibId).toBe(14525056);
    expect(res.confidence).toBe('high');
    expect(res.candidates[0]?.previewLines).toEqual(['Look at my horse, my horse is amazing']);
    expect(res.track.lines[0]?.start).toBeCloseTo(6.08, 2);
    expect(res.track.lines[0]?.text).toBe('Look at my horse, my horse is amazing');
  });

  it('classifies confidence (high / ambiguous / none), deduplicates candidates, and populates 2-line previewLines', async () => {
    // 1. Exact /api/get synced match -> 'high' confidence + 2 preview lines
    const mockExactFetch: FetchLike = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/get') {
        return makeMockResponse(200, {
          id: 42,
          trackName: 'Blinding Lights',
          artistName: 'The Weeknd',
          albumName: 'After Hours',
          duration: 200,
          syncedLyrics:
            '[00:10.00]Yeah\n[00:12.50]I been tryna call\n[00:15.00]I been on my own for long enough',
          plainLyrics: 'Yeah\nI been tryna call\nI been on my own for long enough',
        });
      }
      return makeMockResponse(404, {});
    };
    const exactRes = await lookupLyrics(
      { artist: 'The Weeknd', title: 'Blinding Lights', durationSec: 200 },
      mockExactFetch,
    );
    expect(exactRes.confidence).toBe('high');
    expect(exactRes.candidates).toHaveLength(1);
    expect(exactRes.candidates[0]?.previewLines).toEqual(['Yeah', 'I been tryna call']);
    expect(exactRes.candidates[0]?.albumName).toBe('After Hours');
    expect(exactRes.candidates[0]?.isSynced).toBe(true);

    // 2. Competing distinct-artist covers within 0.12 score -> 'ambiguous' + deduplication + cap at 5
    const mockAmbiguousV1Fetch: FetchLike = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/v2/search') {
        return makeMockResponse(200, []);
      }
      if (url.pathname === '/api/search' && url.searchParams.get('q') === 'Hallelujah') {
        return makeMockResponse(200, [
          {
            id: 201,
            trackName: 'Hallelujah',
            artistName: 'Jeff Buckley',
            duration: 413,
            syncedLyrics: '[00:20.00]Now I heard there was a secret chord\n[00:25.00]That David played and it pleased the Lord',
          },
          // Duplicate of Jeff Buckley (different ID, same artist/track/firstLine) -> must deduplicate!
          {
            id: 202,
            trackName: 'Hallelujah',
            artistName: 'Jeff Buckley',
            duration: 413,
            syncedLyrics: '[00:20.00]Now I heard there was a secret chord\n[00:25.00]That David played and it pleased the Lord',
          },
          {
            id: 203,
            trackName: 'Hallelujah',
            artistName: 'Leonard Cohen',
            duration: 279,
            syncedLyrics: '[00:10.00]Now I heard there was a secret chord\n[00:15.00]That David played',
          },
          {
            id: 204,
            trackName: 'Hallelujah',
            artistName: 'Rufus Wainwright',
            duration: 248,
            syncedLyrics: '[00:12.00]I heard there was a secret chord\n[00:17.00]That David played',
          },
          {
            id: 205,
            trackName: 'Hallelujah',
            artistName: 'Pentatonix',
            duration: 268,
            syncedLyrics: '[00:08.00]Well I heard there was a secret chord\n[00:14.00]That David played',
          },
          {
            id: 206,
            trackName: 'Hallelujah',
            artistName: 'Alexandra Burke',
            duration: 217,
            syncedLyrics: '[00:09.00]I heard there was a secret chord\n[00:14.00]That David played',
          },
          {
            id: 207,
            trackName: 'Hallelujah',
            artistName: 'KD Lang',
            duration: 300,
            syncedLyrics: '[00:11.00]Now I heard there was a secret chord\n[00:16.00]That David played',
          },
        ]);
      }
      return makeMockResponse(404, {});
    };

    const ambigRes = await lookupLyrics(
      { youtubeTitle: 'Hallelujah', youtubeChannel: 'Acoustic Covers TV' },
      mockAmbiguousV1Fetch,
    );
    expect(ambigRes.confidence).toBe('ambiguous');
    expect(ambigRes.candidates).toHaveLength(5);
    // Duplicate Jeff Buckley (id 202) was collapsed into a single entry
    const buckleyCount = ambigRes.candidates.filter((c) => c.artistName === 'Jeff Buckley').length;
    expect(buckleyCount).toBe(1);
    expect(ambigRes.candidates[0]?.previewLines).toHaveLength(2);
    expect(ambigRes.candidates[0]?.track.isSynced).toBe(true);

    // 3. Plain-only match -> 'ambiguous' with plain preview lines
    const mockPlainOnlyFetch: FetchLike = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/get') {
        return makeMockResponse(200, {
          id: 301,
          trackName: 'Rare Folk Song',
          artistName: 'Local Singer',
          duration: 180,
          syncedLyrics: null,
          plainLyrics: 'First plain line\nSecond plain line\nThird plain line',
        });
      }
      return makeMockResponse(200, []);
    };
    const plainRes = await lookupLyrics(
      { artist: 'Local Singer', title: 'Rare Folk Song', durationSec: 180 },
      mockPlainOnlyFetch,
    );
    expect(plainRes.confidence).toBe('ambiguous');
    expect(plainRes.candidates).toHaveLength(1);
    expect(plainRes.candidates[0]?.isSynced).toBe(false);
    expect(plainRes.candidates[0]?.previewLines).toEqual(['First plain line', 'Second plain line']);

    // 4. Zero lyric hits (404 / instrumental only) -> 'none' + empty candidates
    const mockNoneFetch: FetchLike = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/v2/search' || url.pathname === '/api/search') {
        return makeMockResponse(200, [
          {
            id: 401,
            trackName: 'Instrumental Piece',
            artistName: 'Solo Piano',
            instrumental: true,
            hasSyncedLyrics: false,
            hasPlainLyrics: false,
          },
        ]);
      }
      return makeMockResponse(404, {});
    };
    const noneRes = await lookupLyrics(
      { artist: 'Solo Piano', title: 'Instrumental Piece' },
      mockNoneFetch,
    );
    expect(noneRes.confidence).toBe('none');
    expect(noneRes.candidates).toEqual([]);
  });
});

describe('romanize', () => {
  it('romanizes Korean Hangul (incl. liaison & ㄹ+ㄹ -> ll), Turkish, German, Spanish, and detects script language hints', () => {
    expect(romanizeForCtc('나는 반딧불')).toBe('naneun banditbul');
    expect(romanizeForCtc('빛나는 별')).toBe('bitnaneun byeol');
    // Korean liaison (연음) and ㄹ+ㄹ -> ll (e.g. Hwang Karam — 나는 반딧불)
    expect(romanizeForCtc('알았어요')).toBe('arasseoyo');
    expect(romanizeForCtc('별인')).toBe('byeorin');
    expect(romanizeForCtc('없었죠')).toBe('eopseotjyo');
    expect(romanizeForCtc('몰랐어요')).toBe('mollasseoyo');
    expect(romanizeForCtc('벌레라는 것을')).toBe('beolleraneun geoseul');
    expect(romanizeForCtc('좋아요')).toBe('joayo');
    expect(romanizeForCtc('읽어')).toBe('ilgeo');
    expect(romanizeForCtc('Fußabdrücke')).toBe('fussabdrucke');
    expect(romanizeForCtc("Şımarık İstanbul'da")).toBe("simarik istanbul'da");

    expect(detectScriptLanguageHint('나는 반딧불')).toBe('ko');
    expect(detectScriptLanguageHint('Gidecek yerim mi var ağları')).toBe('tr');
    expect(detectScriptLanguageHint('Ich könnte Fußabdrücke sehen')).toBe('de');
    expect(detectScriptLanguageHint('Hello world')).toBe('en');
  });

  it('converts Hiragana & Katakana to Modified Hepburn Romaji synchronously (Tier 1)', () => {
    expect(containsJapaneseScript('先端を握り、付けましょう兄貴！')).toBe(true);
    expect(containsKanji('先端を握り、付けましょう兄貴！')).toBe(true);
    expect(containsJapaneseScript('Hello world')).toBe(false);
    expect(containsKanji('ひらがな')).toBe(false);

    // Basic hiragana, katakana & digraphs
    expect(kanaToRomaji('きゃしゃちゃじゃ')).toBe('kyashachaja');
    expect(kanaToRomaji('ふぁてぃシェチェヴァ')).toBe('fatishecheva');

    // Sokuon consonant doubling (っ / ッ)
    expect(kanaToRomaji('まって')).toBe('matte');
    expect(kanaToRomaji('こっち')).toBe('kotchi');
    expect(kanaToRomaji('さっか')).toBe('sakka');

    // Prolonged sound mark (ー)
    expect(kanaToRomaji('ラーメン')).toBe('raamen');
    expect(kanaToRomaji('スター')).toBe('sutaa');

    // Syllabic ん / ン before vowel or y
    expect(kanaToRomaji('しんや')).toBe("shin'ya");
    expect(kanaToRomaji('かんい')).toBe("kan'i");
    expect(kanaToRomaji('にほん')).toBe('nihon');

    // Punctuation & synchronous romanizeForCtc integration
    expect(kanaToRomaji('こんにちは、せかい！すごい？はい。')).toBe('konnichiha, sekai! sugoi? hai.');
    expect(romanizeForCtc('ラーメン！')).toBe('raamen!');
  });

  it('converts real Japanese Kanji + grammatical particles to Hepburn Romaji via @patdx/kuromoji (Tier 2)', async () => {
    const line1 = await romanizeJapaneseText('先端を握り、付けましょう兄貴！');
    expect(line1).toContain('sentan');
    expect(line1).toContain('nigiri');
    expect(line1).toContain('tsukemashou');
    expect(line1).toContain('aniki');

    const line2 = await romanizeJapaneseText('柱も桁も、入れましょう兄貴！');
    expect(line2).toContain('hashira');
    expect(line2).toContain('keta');
    expect(line2).toContain('iremashou');
    expect(line2).toContain('aniki');

    const particles = await romanizeJapaneseText('私は学校へ行きます');
    expect(particles).toBe('watashi wa gakkou e ikimasu');

    // Sokuon across verb stem + conjunctive particle boundary (言っ + て)
    const sokuonVerb = await romanizeJapaneseText('言ってみたい');
    expect(sokuonVerb).toBe('ittemitai');
  });

  it('enriches Japanese LyricsTrack lines with grouped singing phrases, romanized readings, and monotonic word timings', async () => {
    const rawTrack: LyricsTrack = {
      source: 'lrclib',
      isSynced: true,
      hasWordSync: false,
      offsetMs: 0,
      lines: [
        { start: 2.0, end: 5.0, text: '先端を握り、付けましょう兄貴！', words: [] },
        { start: 5.5, end: 8.5, text: '柱も桁も、入れましょう兄貴！', words: [] },
        {
          start: 9.0,
          end: 11.5,
          text: '私は 学校へ 行きます',
          words: [
            { word: '私は', start: 9.0, end: 9.8 },
            { word: '学校へ', start: 9.8, end: 10.7 },
            { word: '行きます', start: 10.7, end: 11.5 },
          ],
        },
      ],
      plainLyrics: '先端を握り、付けましょう兄貴！\n柱も桁も、入れましょう兄貴！\n私は 学校へ 行きます',
    };

    const enriched = await enrichLyricsTrackWithJapaneseRomaji(rawTrack);
    expect(enriched.hasWordSync).toBe(true);
    expect(enriched.lines).toHaveLength(3);

    // Line 0 (unspaced): grouped into natural phrases with monotonic timings and romaji
    const l0 = enriched.lines[0];
    expect(l0?.words.length).toBeGreaterThanOrEqual(3);
    expect(l0?.words.map((w) => w.romanized).join(' ')).toContain('sentan o');
    expect(l0?.words.map((w) => w.romanized).join(' ')).toContain('tsukemashou');
    expect(l0?.words.map((w) => w.romanized).join(' ')).toContain('aniki!');
    expect(l0?.words[0]?.start).toBeCloseTo(2.0, 2);
    for (let i = 1; i < (l0?.words.length ?? 0); i++) {
      const prev = l0?.words[i - 1];
      const curr = l0?.words[i];
      expect(curr!.start).toBeGreaterThanOrEqual(prev!.end - 1e-4);
      expect(curr!.end).toBeGreaterThanOrEqual(curr!.start);
      expect(curr!.end).toBeLessThanOrEqual(l0!.end + 1e-4);
    }

    // Line 2 (pre-spaced): preserves exact timestamps and populates romanized on each word
    const l2 = enriched.lines[2];
    expect(l2?.words.map((w) => w.romanized)).toEqual(['watashi wa', 'gakkou e', 'ikimasu']);
    expect(l2?.words[0]?.start).toBe(9.0);
    expect(l2?.words[2]?.end).toBe(11.5);
  });
});

describe('ctcAligner', () => {
  it('recovers a +7500 ms intro offset through -9 dB continuous backing bleed via p15 adaptive VAD', () => {
    const albumLines: LyricLine[] = [
      { start: 1.5, end: 4.0, text: 'First phrase here', words: [] },
      { start: 5.5, end: 7.5, text: 'Second shorter line', words: [] },
      { start: 10.0, end: 13.5, text: 'Third chorus line', words: [] },
      { start: 15.0, end: 17.5, text: 'Final line here', words: [] },
    ];
    const trueOffsetSec = 7.5;
    const bursts = albumLines.map((ln) => [ln.start + trueOffsetSec, ln.end + trueOffsetSec] as const);

    const noisyStem = synthesizeBursts(30.0, bursts, 9.0);
    const vad = computeVocalActivityMask(noisyStem);
    expect(vad.activeRatio).toBeGreaterThan(0.2);
    expect(vad.activeRatio).toBeLessThan(0.7);

    const drift = detectLyricsDrift(noisyStem, albumLines);
    expect(Math.abs(drift.estimatedOffsetMs - 7500)).toBeLessThanOrEqual(60);
    expect(drift.correlationAtBest).toBeGreaterThan(0.85);
    expect(drift.recommendedMode).toBe('shifted_windowed_ctc');
  });

  it('guards automatic global drift shifts against partial clips, weak improvements, and bogus pre-vocal shifts', () => {
    // 1. findFirstVocalOnsetSec skips a brief 0.2 s blip at 1.0 s and locks onto sustained singing at 17.0 s
    const stem = synthesizeBursts(
      30.0,
      [
        [1.0, 1.2],
        [17.0, 22.0],
      ],
      12.0,
    );
    const onset = findFirstVocalOnsetSec(stem, 0.5);
    expect(onset).not.toBeNull();
    expect(onset!).toBeGreaterThanOrEqual(16.9);
    expect(onset!).toBeLessThanOrEqual(17.1);
    expect(findFirstVocalOnsetSec(new Float32Array(16000 * 5))).toBeNull();

    const fullSongLines: LyricLine[] = [
      { start: 5.0, end: 9.0, text: '나는 내가 빛나는 별인 줄 알았어요', words: [] },
      { start: 60.0, end: 65.0, text: '한 번도 의심한 적 없었죠', words: [] },
      { start: 180.0, end: 185.0, text: '몰랐어요 난 내가 벌레라는 것을', words: [] },
    ];

    const strongPositiveMvDrift = {
      estimatedOffsetMs: 12000,
      correlationAtZero: 0.22,
      correlationAtBest: 0.78,
      correlationImprovement: 0.56,
      recommendedMode: 'shifted_windowed_ctc' as const,
      reason: 'MV intro offset',
    };

    // Accepts legitimate +12000 ms MV intro shift on a full song landing right on firstVocalOnsetSec = 17.0 s
    expect(
      shouldApplyAutoDriftShift({
        drift: strongPositiveMvDrift,
        lines: fullSongLines,
        audioDurationSec: 200,
        firstVocalOnsetSec: 17.0,
      }),
    ).toBe(true);

    // Rejects partial Stop & Sing Now clip (< 45 s or < 60% of lastLineEnd = 185 s)
    expect(
      shouldApplyAutoDriftShift({
        drift: strongPositiveMvDrift,
        lines: fullSongLines,
        audioDurationSec: 32,
        firstVocalOnsetSec: 17.0,
      }),
    ).toBe(false);
    expect(
      shouldApplyAutoDriftShift({
        drift: strongPositiveMvDrift,
        lines: fullSongLines,
        audioDurationSec: 90, // 90 < 185 * 0.60 = 111
        firstVocalOnsetSec: 17.0,
      }),
    ).toBe(false);

    // Rejects weak correlation or weak improvement (ballad with already-good sync)
    expect(
      shouldApplyAutoDriftShift({
        drift: {
          ...strongPositiveMvDrift,
          correlationAtBest: 0.44,
          correlationImprovement: 0.2,
        },
        lines: fullSongLines,
        audioDurationSec: 200,
        firstVocalOnsetSec: 17.0,
      }),
    ).toBe(false);
    expect(
      shouldApplyAutoDriftShift({
        drift: {
          ...strongPositiveMvDrift,
          correlationAtZero: 0.68,
          correlationAtBest: 0.78,
          correlationImprovement: 0.1,
        },
        lines: fullSongLines,
        audioDurationSec: 200,
        firstVocalOnsetSec: 17.0,
      }),
    ).toBe(false);

    // Rejects bogus -6000 ms shift that pulls Line 1 (already aligned at 15.0 s) before firstVocalOnsetSec (15.0 s)
    const alignedBalladLines: LyricLine[] = [
      { start: 15.0, end: 19.0, text: 'First ballad line', words: [] },
      { start: 180.0, end: 185.0, text: 'Final ballad line', words: [] },
    ];
    expect(
      shouldApplyAutoDriftShift({
        drift: {
          estimatedOffsetMs: -6000,
          correlationAtZero: 0.35,
          correlationAtBest: 0.62,
          correlationImprovement: 0.27,
          recommendedMode: 'shifted_windowed_ctc',
          reason: 'spurious negative shift',
        },
        lines: alignedBalladLines,
        audioDurationSec: 200,
        firstVocalOnsetSec: 15.0,
      }),
    ).toBe(false);
  });

  it('performs exact expanded-state CTC Viterbi alignment enforcing repeat-token blanks & Hangul romanization', () => {
    // 1. Repeat-letter CTC rule: "hello" has consecutive 'l', 'l' requiring blank between them
    const vocab: Record<string, number> = {
      '<blank>': 0,
      h: 1,
      e: 2,
      l: 3,
      o: 4,
    };
    const V = 5;
    const makeFrame = (tok: string, p = 0.9): Float32Array => {
      const other = (1 - p) / (V - 1);
      const arr = new Float32Array(V).fill(Math.log(other));
      const idx = vocab[tok];
      if (idx !== undefined) {
        arr[idx] = Math.log(p);
      }
      return arr;
    };

    // Frames (20 ms each): 0..3 blank, 4..5 h, 6..7 e, 8..9 l, 10..11 blank, 12..13 l, 14..15 o, 16..19 blank
    const seq = [
      '<blank>', '<blank>', '<blank>', '<blank>',
      'h', 'h', 'e', 'e', 'l', 'l', '<blank>', '<blank>', 'l', 'l', 'o', 'o',
      '<blank>', '<blank>', '<blank>', '<blank>',
    ];
    const logProbs = seq.map((tok) => makeFrame(tok));
    const aligned = viterbiCtcAlign(logProbs, [1, 2, 3, 3, 4], 0, 0.02);

    expect(aligned).toHaveLength(5);
    expect(aligned[0]?.startFrame).toBe(4);
    expect(aligned[2]?.endFrame).toBe(10); // first 'l'
    expect(aligned[3]?.startFrame).toBe(12); // second 'l' separated by mandatory blank
    expect(aligned[4]?.endFrame).toBe(16);
    expect(aligned[0]?.confidence).toBeCloseTo(0.9, 1);

    // 2. Korean Hangul word alignment via alignWordsWithCtc ("나는" -> naneun, "반딧불" -> banditbul)
    const koVocab: Record<string, number> = {
      '<blank>': 0,
      n: 1,
      a: 2,
      e: 3,
      u: 4,
      b: 5,
      d: 6,
      i: 7,
      t: 8,
      l: 9,
    };
    const Vko = 10;
    const makeKoFrame = (tok: string, p = 0.9): Float32Array => {
      const other = (1 - p) / (Vko - 1);
      const arr = new Float32Array(Vko).fill(Math.log(other));
      const idx = koVocab[tok];
      if (idx !== undefined) {
        arr[idx] = Math.log(p);
      }
      return arr;
    };
    const koSeq = [
      '<blank>', '<blank>',
      'n', 'a', 'n', 'e', 'u', 'n',
      '<blank>', '<blank>',
      'b', 'a', 'n', 'd', 'i', 't', 'b', 'u', 'l',
      '<blank>', '<blank>',
    ];
    const koWords = alignWordsWithCtc(
      koSeq.map((t) => makeKoFrame(t)),
      ['나는', '반딧불'],
      koVocab,
      0.02,
      0,
    );
    expect(koWords.map((w) => w.word)).toEqual(['나는', '반딧불']);
    expect(koWords[0]?.romanized).toBe('naneun');
    expect(koWords[1]?.romanized).toBe('banditbul');
    expect(koWords[0]?.start).toBeCloseTo(0.04, 3);
    expect(koWords[0]?.end).toBeCloseTo(0.16, 3);
    expect(koWords[1]?.start).toBeCloseTo(0.2, 3);
    expect(koWords[1]?.end).toBeCloseTo(0.38, 3);
  });

  it('validates MMS_FA_VOCAB, plans/stitches overlapped chunks cleanly, and aligns multilingual Turkish/Korean/Japanese Kanji lines', async () => {
    // 1. Exact 29-token MMS_FA vocab contract
    expect(Object.keys(MMS_FA_VOCAB)).toHaveLength(29);
    expect(MMS_FA_VOCAB['-']).toBe(MMS_FA_BLANK_ID);
    expect(MMS_FA_VOCAB['a']).toBe(1);
    expect(MMS_FA_VOCAB["'"]).toBe(25);
    expect(MMS_FA_VOCAB['*']).toBe(MMS_FA_STAR_ID);
    expect(MMS_FA_EMISSION_VOCAB_SIZE).toBe(28);

    // 2. Chunk planning & overlap-trimmed stitching (both already-log_probs with star col 28 and raw logits)
    const slices = planAudioChunks(60 * 16000, 16000, 28, 2);
    expect(slices).toHaveLength(3);
    expect(slices[0]).toEqual({ index: 0, startSample: 0, endSample: 28 * 16000, trimLeftSec: 0, trimRightSec: 1 });
    expect(slices[1]).toEqual({ index: 1, startSample: 26 * 16000, endSample: 54 * 16000, trimLeftSec: 1, trimRightSec: 1 });
    expect(slices[2]).toEqual({ index: 2, startSample: 52 * 16000, endSample: 60 * 16000, trimLeftSec: 1, trimRightSec: 0 });

    const makeMmsLogProbChunk = (numFrames: number, activeId: number): Float32Array => {
      const data = new Float32Array(numFrames * 29);
      const pHigh = 0.9;
      const pOther = (1 - pHigh) / 27;
      for (let f = 0; f < numFrames; f++) {
        for (let v = 0; v < 28; v++) {
          data[f * 29 + v] = Math.log(v === activeId ? pHigh : pOther);
        }
        data[f * 29 + 28] = 0.0; // MMS_FA constant star token
      }
      return data;
    };

    const rawLogitChunk = new Float32Array(10 * 29);
    for (let f = 0; f < 10; f++) {
      rawLogitChunk[f * 29 + 1] = 5.0; // raw positive logit -> requires log_softmax!
    }

    const stitched = stitchChunkLogProbs(
      [
        {
          data: makeMmsLogProbChunk(20, 1), // 0..0.40s, trim 0.10s right -> 15 frames
          numFrames: 20,
          vocabSize: 29,
          chunkDurationSec: 0.4,
          trimLeftSec: 0,
          trimRightSec: 0.1,
        },
        {
          data: rawLogitChunk, // 10 frames (0.20s), trim 0.10s left -> 5 frames
          numFrames: 10,
          vocabSize: 29,
          chunkDurationSec: 0.2,
          trimLeftSec: 0.1,
          trimRightSec: 0,
        },
      ],
      0.4,
    );
    expect(stitched.frames).toHaveLength(20);
    expect(stitched.frames[0]?.length).toBe(28); // star col 28 stripped
    expect(stitched.frameDurationSec).toBeCloseTo(0.02, 4);
    // Verify raw logit chunk was converted to valid log-probabilities summing to 1.0
    const sumExpTail = Array.from(stitched.frames[19] ?? []).reduce((s, lp) => s + Math.exp(lp), 0);
    expect(sumExpTail).toBeCloseTo(1.0, 3);

    // 3. LRC/header stripping + multilingual preparation (Turkish, Korean, Japanese Kanji, hyphenated word)
    expect(
      extractCleanLinesForCtc(
        '[ti:Demo]\n[Nakarat]\n[00:03.16]Tut şunun\n[00:05.00]Spider-Man',
      ),
    ).toEqual(['Tut şunun', 'Spider-Man']);

    const prepared = await prepareLyricsLinesForCtc(
      '[Chorus]\nTut şunun\n나는 별\n先端を握り',
    );
    expect(prepared).toHaveLength(3);
    expect(prepared[2]?.words.map((w) => w.displayWord)).toEqual(['先端を', '握り']);
    expect(prepared[2]?.words.map((w) => w.romanized)).toEqual(['sentan o', 'nigiri']);

    // Build synthetic MMS_FA emission matrix matching: tutsunun | naneunbyeol | sentanonigiri
    const targetSeq = [
      '-', '-',
      't', 'u', 't', '-', 's', 'u', 'n', 'u', 'n', '-', '-',
      'n', 'a', 'n', 'e', 'u', 'n', '-', 'b', 'y', 'e', 'o', 'l', '-', '-',
      's', 'e', 'n', 't', 'a', 'n', 'o', '-', 'n', 'i', 'g', 'i', 'r', 'i', '-', '-',
    ];
    const frames: Float32Array[] = targetSeq.map((ch) => {
      const arr = new Float32Array(28).fill(Math.log(0.1 / 27));
      const idx = MMS_FA_VOCAB[ch] ?? 0;
      arr[idx] = Math.log(0.9);
      return arr;
    });

    const lines = alignPreparedLinesWithCtc(frames, prepared, MMS_FA_VOCAB, 0.02, MMS_FA_BLANK_ID);
    expect(lines).toHaveLength(3);
    expect(lines[0]?.text).toBe('Tut şunun');
    expect(lines[0]?.words.map((w) => w.word)).toEqual(['Tut', 'şunun']);
    expect(lines[1]?.words.map((w) => w.word)).toEqual(['나는', '별']);
    expect(lines[1]?.words[0]?.romanized).toBe('naneun');
    expect(lines[2]?.words.map((w) => w.word)).toEqual(['先端を', '握り']);
    expect(lines[2]?.words.map((w) => w.romanized)).toEqual(['sentan o', 'nigiri']);

    // Strictly monotonic non-overlapping line and word timestamps
    for (let i = 1; i < lines.length; i++) {
      expect(lines[i]!.start).toBeGreaterThanOrEqual(lines[i - 1]!.end);
    }
  });
});

describe('plainAutoSync', () => {
  it('skips leading intro silence (0–5 s silent, 5–15 s active) and interpolates word timings', () => {
    const vocal = synthesizeBursts(18.0, [[5.0, 15.0]]);
    const plainText = [
      'Tut şunun ucunu döşeyelim abi',
      'Kolonları kirişleri dolanalım abi',
      'Mutfağa banyoya ulaşalım abi',
      'Hiç bir şey olmaz Fırat bu abi',
    ].join('\n');

    const track = autoSyncPlainLyricsToVocals(plainText, vocal, 16000, 18.0);
    expect(track.source).toBe('user-pasted');
    expect(track.isSynced).toBe(true);
    expect(track.hasWordSync).toBe(true);
    expect(track.lines).toHaveLength(4);

    // First line must start near 5.0 s (not 0 s), and last line must end near 15.0 s.
    expect(track.lines[0]?.start).toBeGreaterThanOrEqual(4.8);
    expect(track.lines[0]?.start).toBeLessThanOrEqual(5.2);
    expect(track.lines[3]?.end).toBeGreaterThanOrEqual(14.8);
    expect(track.lines[3]?.end).toBeLessThanOrEqual(15.2);

    // Every line has valid monotonic interpolated words for smooth 60 fps sweeps.
    for (let i = 0; i < track.lines.length; i++) {
      const ln = track.lines[i];
      expect(ln).toBeDefined();
      expect(ln?.words.length).toBeGreaterThan(0);
      if (i > 0) {
        const prev = track.lines[i - 1];
        expect(ln!.start).toBeGreaterThanOrEqual(prev!.end - 1e-4);
      }
    }
  });

  it('skips mid-song instrumental breaks cleanly (5–10 s active, 10–18 s silent, 18–23 s active)', () => {
    // Include -10 dB continuous backing bleed + a short 180 ms breath dip inside the first span
    // to verify bleed-adaptive p15 thresholding and 250 ms hangover bridging simultaneously.
    const vocal = synthesizeBursts(
      26.0,
      [
        [5.0, 7.4],
        [7.58, 10.0],
        [18.0, 23.0],
      ],
      10.0,
    );
    const spans = detectVocalSpans(vocal, 16000, 26.0);
    expect(spans).toHaveLength(2);
    expect(spans[0]?.start).toBeCloseTo(5.0, 1);
    expect(spans[0]?.end).toBeCloseTo(10.0, 1);
    expect(spans[1]?.start).toBeCloseTo(18.0, 1);
    expect(spans[1]?.end).toBeCloseTo(23.0, 1);

    const plainText = [
      'First verse line number one',
      'First verse line number two',
      'Second verse line number one',
      'Second verse line number two',
    ].join('\n');

    const track = autoSyncPlainLyricsToVocals(plainText, vocal, 16000, 26.0);
    expect(track.lines).toHaveLength(4);

    // First two lines map into [5, 10]; last two lines jump past [10, 18] into [18, 23].
    expect(track.lines[0]?.start).toBeGreaterThanOrEqual(4.8);
    expect(track.lines[1]?.end).toBeLessThanOrEqual(10.2);
    expect(track.lines[2]?.start).toBeGreaterThanOrEqual(17.8);
    expect(track.lines[3]?.end).toBeLessThanOrEqual(23.2);

    // No line may straddle the silent 10–18 s break.
    for (const ln of track.lines) {
      const overlapsBreak = ln.start < 17.5 && ln.end > 10.5;
      expect(overlapsBreak).toBe(false);
    }
  });

  it('strips bracketed and standalone section headers like [Nakarat] cleanly while preserving parenthetical lyrics', () => {
    const vocal = synthesizeBursts(16.0, [[2.0, 12.0]]);
    const plainText = `
      [Intro]
      [Verse 1]
      Tut şunun ucunu döşeyelim abi
      (Tut şunun ucunu döşeyelim abi)

      [Nakarat]
      Nakarat:
      Kuş gibi uçma, Fırat'tan şaşma
      [Outro]
    `;

    const track = autoSyncPlainLyricsToVocals(plainText, vocal, 16000, 16.0);
    expect(track.lines.map((l) => l.text)).toEqual([
      'Tut şunun ucunu döşeyelim abi',
      '(Tut şunun ucunu döşeyelim abi)',
      "Kuş gibi uçma, Fırat'tan şaşma",
    ]);
    expect(track.plainLyrics).not.toContain('[Nakarat]');
    expect(track.plainLyrics).not.toContain('[Verse 1]');
  });

  it('falls back to valid ordered timestamps across [0.05*dur, 0.95*dur] on a silent or empty vocal stem', () => {
    const silentVocal = new Float32Array(16000 * 20); // 20 s of pure silence
    const plainText = 'Line alpha\nLine beta longer text here\nLine gamma';

    const track = autoSyncPlainLyricsToVocals(plainText, silentVocal, 16000, 20.0);
    expect(track.source).toBe('user-pasted');
    expect(track.isSynced).toBe(true);
    expect(track.hasWordSync).toBe(true);
    expect(track.lines).toHaveLength(3);
    expect(track.lines[0]?.start).toBeCloseTo(1.0, 2); // 0.05 * 20
    expect(track.lines[2]?.end).toBeCloseTo(19.0, 2); // 0.95 * 20

    // Strictly ordered and weighted (middle line is longer than first/third).
    const dur0 = (track.lines[0]?.end ?? 0) - (track.lines[0]?.start ?? 0);
    const dur1 = (track.lines[1]?.end ?? 0) - (track.lines[1]?.start ?? 0);
    const dur2 = (track.lines[2]?.end ?? 0) - (track.lines[2]?.start ?? 0);
    expect(dur1).toBeGreaterThan(dur0);
    expect(dur1).toBeGreaterThan(dur2);
    expect(track.lines[1]!.start).toBeGreaterThanOrEqual(track.lines[0]!.end);
    expect(track.lines[2]!.start).toBeGreaterThanOrEqual(track.lines[1]!.end);

    // Also verify empty Float32Array works identically.
    const emptyStemTrack = autoSyncPlainLyricsToVocals(plainText, new Float32Array(0), 16000, 20.0);
    expect(emptyStemTrack.isSynced).toBe(true);
    expect(emptyStemTrack.lines).toHaveLength(3);
    expect(emptyStemTrack.lines[0]?.start).toBeCloseTo(1.0, 2);
  });

  it('ignores isolated piano intro & guitar-solo bleed blips while bridging 0.38 s ballad comma breaths', () => {
    const sr = 16000;
    const durSec = 120.0;
    const vocal = new Float32Array(Math.round(durSec * sr));

    const addTone = (startSec: number, endSec: number, amp: number, freqHz: number): void => {
      const i0 = Math.max(0, Math.round(startSec * sr));
      const i1 = Math.min(vocal.length, Math.round(endSec * sr));
      const omega = (2 * Math.PI * freqHz) / sr;
      for (let i = i0; i < i1; i++) {
        vocal[i] = (vocal[i] ?? 0) + amp * Math.sin(omega * i);
      }
    };

    // 27 s piano intro containing two faint 180 ms bleed blips at 5 s and 14 s
    addTone(5.0, 5.18, 0.14, 260);
    addTone(14.0, 14.18, 0.14, 290);
    // Verse 1: 27..65 s with a 0.38 s comma/emotional breath at 44.0..44.38 s
    addTone(27.0, 44.0, 0.6, 330);
    addTone(44.38, 65.0, 0.6, 330);
    // 15 s mid-song guitar solo (65..80 s) containing a 220 ms bleed blip at 72 s
    addTone(72.0, 72.22, 0.2, 440);
    // Verse 2: 80..115 s with a 0.38 s comma breath at 96.0..96.38 s
    addTone(80.0, 96.0, 0.6, 330);
    addTone(96.38, 115.0, 0.6, 330);

    const spans = detectVocalSpans(vocal, sr, durSec);
    expect(spans).toHaveLength(2);
    expect(spans[0]?.start).toBeCloseTo(27.0, 1);
    expect(spans[0]?.end).toBeCloseTo(65.0, 1);
    expect(spans[1]?.start).toBeCloseTo(80.0, 1);
    expect(spans[1]?.end).toBeCloseTo(115.0, 1);

    const balladLyrics = [
      '나는 내가 빛나는 별인 줄 알았어요',
      '한 번도 의심한 적 없었죠',
      '몰랐어요 난 내가 벌레라는 것을',
      '그래도 괜찮아 난 눈부시니까',
      '하늘에서 떨어져 내린 작은 빛',
      '어두운 밤을 밝히는 반딧불',
    ].join('\n');

    const track = autoSyncPlainLyricsToVocals(balladLyrics, vocal, sr, durSec);
    expect(track.lines).toHaveLength(6);
    // Line 1 must start cleanly near 27 s (NOT stolen by the 5 s or 14 s piano bleed blips!)
    expect(track.lines[0]?.start).toBeGreaterThanOrEqual(26.8);
    expect(track.lines[0]?.start).toBeLessThanOrEqual(27.3);

    // ZERO lines may fall inside or straddle the 65..80 s guitar solo break
    for (const ln of track.lines) {
      const overlapsSolo = ln.start < 79.5 && ln.end > 65.5;
      expect(overlapsSolo).toBe(false);
    }
  });
});
