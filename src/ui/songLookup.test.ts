/** Unit tests for working out a song's title and artist from an uploaded file. */

import { afterEach, describe, expect, it, vi } from 'vitest';
import { coreTitle } from '../lyrics';
import {
  buildUploadedSongMetadata,
  hasLyricText,
  isFromAnotherSong,
  resolveSongLyrics,
  titleFromFileName,
} from './songLookup';

describe('titleFromFileName', () => {
  it.each([
    ['Tarkan - Şımarık.mp3', 'Tarkan - Şımarık'],
    ['03 - Goca Dünya.flac', 'Goca Dünya'],
    ['12. Hello.m4a', 'Hello'],
    ['Adele_-_Hello.mp4', 'Adele - Hello'],
    ['Adele - Hello (Official Music Video) [YQHsXMglC9A].webm', 'Adele - Hello (Official Music Video)'],
    ['99 Luftballons.mp3', '99 Luftballons'],
    ['1979.mp3', '1979'],
    ['Mr. Brightside', 'Mr. Brightside'],
  ])('%s -> %s', (fileName, expected) => {
    expect(titleFromFileName(fileName)).toBe(expected);
  });
});

describe('buildUploadedSongMetadata', () => {
  const mp3 = { name: 'track01.mp3', type: 'audio/mpeg' };

  it('trusts the tags of a music file exactly as written', () => {
    const meta = buildUploadedSongMetadata(
      'file-1',
      mp3,
      { hasVideo: false, title: 'Hurt - Live', artist: 'Johnny Cash', coverUrl: 'data:image/jpeg;base64,x' },
      200,
    );
    expect(meta).toMatchObject({
      id: 'file-1',
      title: 'Hurt - Live',
      artist: 'Johnny Cash',
      durationSec: 200,
      thumbnailUrl: 'data:image/jpeg;base64,x',
    });
    expect(meta.videoType).toBeUndefined();
  });

  it('parses the file name when there are no tags', () => {
    const file = { name: 'Adele_-_Hello (Official Video).mp3', type: 'audio/mpeg' };
    expect(buildUploadedSongMetadata('file-2', file, { hasVideo: false }, 295)).toMatchObject({
      title: 'Hello',
      artist: 'Adele',
    });
  });

  it('treats a downloaded video’s artist tag as a channel name and its title as a video title', () => {
    const file = { name: 'videoplayback.mp4', type: 'video/mp4' };
    const info = { hasVideo: true, title: 'Adele - Hello (Official Music Video)', artist: 'AdeleVEVO' };
    expect(buildUploadedSongMetadata('file-3', file, info, 367)).toMatchObject({
      title: 'Hello',
      artist: 'Adele',
      videoType: 'video/mp4',
    });
  });

  it('leaves the artist blank rather than inventing one', () => {
    expect(buildUploadedSongMetadata('file-4', mp3, { hasVideo: false }, 10)).toMatchObject({
      title: 'track01',
      artist: '',
    });
  });
});

describe('coreTitle', () => {
  it.each([
    ['Deli - Türkiye 🇹🇷 - Grand Final - Eurovision 2008', 'Deli'],
    ['DELİ (Eurovision 2008 Final) [Canlı]', 'DELİ'],
    ['Everyway That I Can - Turkey - Eurovision 2003 Winner', 'Everyway That I Can'],
    ['Eurovision 2008: Mor ve Ötesi', 'Mor ve Ötesi'],
    ['mor ve ötesi deli eurovision 2008 live', 'mor ve ötesi deli'],
    ['Official Video | Hurt | HD', 'Hurt'],
    ['Delivery Olive Finale', 'Delivery Olive Finale'],
    ['Jay-Z', 'Jay-Z'],
    ['1979', '1979'],
    ['(Live)', '(Live)'],
  ])('%s -> %s', (title, expected) => {
    expect(coreTitle(title)).toBe(expected);
  });
});

describe('resolveSongLyrics', () => {
  interface Entry { artistName: string; trackName: string; duration: number; syncedLyrics?: string; plainLyrics?: string }
  /** A lyrics service that, like the real one, needs every searched word to match. */
  function serve(entries: readonly Entry[], refuse: (url: string) => boolean = () => false): string[] {
    const asked: string[] = [];
    const fold = (text: string): string => text.normalize('NFKD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/ı/g, 'i');
    const words = (text: string): string[] => fold(text).split(/[^\p{L}\p{N}]+/u).filter(Boolean);
    vi.stubGlobal('fetch', async (input: string) => {
      const url = new URL(input);
      const q = url.searchParams;
      asked.push(`${url.pathname} ${q.get('artist_name') ?? ''}|${q.get('track_name') ?? q.get('q') ?? ''}`);
      if (refuse(decodeURIComponent(input).replaceAll('+', ' '))) return new Response('busy', { status: 429 });
      const records = entries.map((entry, id) => ({ id: id + 1, ...entry }));
      const byId = /^\/api\/get\/(\d+)$/.exec(url.pathname);
      if (byId) {
        const hit = records.find((r) => r.id === Number(byId[1]));
        return Response.json(hit ?? {}, { status: hit ? 200 : 404 });
      }
      if (url.pathname === '/api/get') {
        const hit = records.find((r) => fold(r.artistName) === fold(q.get('artist_name') ?? '') && fold(r.trackName) === fold(q.get('track_name') ?? ''));
        return Response.json(hit ?? {}, { status: hit ? 200 : 404 });
      }
      const wanted = words([q.get('q'), q.get('artist_name'), q.get('track_name')].join(' '));
      return Response.json(records.filter((r) => wanted.every((w) => words(`${r.artistName} ${r.trackName}`).includes(w))));
    });
    return asked;
  }
  const deli: Entry = { artistName: 'mor ve ötesi', trackName: 'Deli', duration: 185, syncedLyrics: '[00:10.00] Aranıyor' };
  const song = (title: string, artist = 'Mor ve Ötesi') => ({ id: 'x', title, artist, durationSec: 185 });
  afterEach(() => vi.unstubAllGlobals());

  it('finds a song whose title is buried in event details', async () => {
    serve([deli]);
    const found = await resolveSongLyrics(song('Deli - Türkiye 🇹🇷 - Grand Final - Eurovision 2008'));
    expect(found.lyrics.lines[0]?.text).toBe('Aranıyor');
    expect(found.lyricConfidence).toBe('high');
  });

  it('finds a song whose artist is introduced by an event', async () => {
    serve([deli]);
    const found = await resolveSongLyrics(song('Deli', 'Eurovision 2008 Turkey: Mor ve Ötesi'));
    expect(found.lyrics.lines[0]?.text).toBe('Aranıyor');
  });

  it('finds a song named without a dash, or with artist and title swapped', async () => {
    serve([deli]);
    expect(await resolveSongLyrics(song('mor ve ötesi deli eurovision 2008 live', ''))).toMatchObject({ lyricConfidence: 'high' });
    serve([{ artistName: 'Deli', trackName: 'Mor ve Ötesi', duration: 185, plainLyrics: 'mislabelled' }, deli]);
    expect((await resolveSongLyrics(song('Mor ve Ötesi', 'Deli'))).lyrics.isSynced).toBe(true);
  });

  it('does not keep searching once the exact song is found, and gives up cleanly on nonsense', async () => {
    const asked = serve([deli]);
    await resolveSongLyrics(song('Deli'));
    expect(asked).toHaveLength(1);
    const found = await resolveSongLyrics(song('zzqx noise', ''));
    expect(found.lyricConfidence).toBe('none');
    expect(hasLyricText(found.lyrics)).toBe(false);
  });

  const soundsDeli: Entry = { artistName: "Sound's Deli", trackName: "Sound's Deli", duration: 197, syncedLyrics: '[00:31.00] With caution, Just keep it fresh' };
  const otherDeli: Entry = { artistName: 'Shayea', trackName: 'Deli', duration: 347, syncedLyrics: '[00:09.00] Another Deli' };
  const cluttered = song('Deli - Türkiye 🇹🇷 - Grand Final - Eurovision 2008');

  it('never settles for another artist’s song because the service was busy', async () => {
    serve([soundsDeli, otherDeli, deli], (url) => /mor ve/i.test(url));
    const found = await resolveSongLyrics(cluttered);
    expect(hasLyricText(found.lyrics)).toBe(false);
    expect(found.incomplete).toBe(true);
  }, 15_000);

  it('rides out a short refusal and still finds the right song', async () => {
    let refusals = 2;
    serve([soundsDeli, otherDeli, deli], (url) => url.includes('/api/get?') && refusals-- > 0);
    const found = await resolveSongLyrics(cluttered);
    expect(found.lyrics.lines[0]?.text).toBe('Aranıyor');
    expect(found.incomplete).toBe(false);
  }, 15_000);

  it('offers songs that merely share the name as choices instead of showing one', async () => {
    serve([otherDeli]);
    const found = await resolveSongLyrics(cluttered);
    expect(hasLyricText(found.lyrics)).toBe(false);
    expect(found.lyricConfidence).toBe('ambiguous');
    expect(found.lyricCandidates.map((c) => c.artistName)).toEqual(['Shayea']);
  });

  it('recognises saved lyrics that belong to another song, unless the user chose them', async () => {
    serve([soundsDeli, deli]);
    const saved = (lrclibId: number, extra: object = {}) => ({
      source: 'lrclib' as const, lrclibId, isSynced: true, hasWordSync: false, offsetMs: 0, lines: [], plainLyrics: 'x', ...extra,
    });
    expect(await isFromAnotherSong(cluttered, saved(1))).toBe(true);
    expect(await isFromAnotherSong(cluttered, saved(2))).toBe(false);
    expect(await isFromAnotherSong(cluttered, saved(1, { confirmedByUser: true }))).toBe(false);
    expect(await isFromAnotherSong(cluttered, saved(9, { matchedArtist: 'Shayea', matchedTitle: 'Deli' }))).toBe(true);
    expect(await isFromAnotherSong(cluttered, { ...saved(1), source: 'user-pasted' })).toBe(false);
    expect(await isFromAnotherSong(cluttered, saved(404))).toBe(false);
  });

  it('uses lyrics stored in the file unless the online match is certain', async () => {
    const timed = '[00:05.00] From the file';
    serve([]);
    expect((await resolveSongLyrics(song('Demo'), timed)).lyrics.lines[0]?.text).toBe('From the file');
    expect(await resolveSongLyrics(song('Demo'), 'Plain words')).toMatchObject({ lyricConfidence: 'high', lyrics: { isSynced: false } });
    serve([deli]);
    expect((await resolveSongLyrics(song('Deli'), timed)).lyrics.lines[0]?.text).toBe('Aranıyor');
  });
});
