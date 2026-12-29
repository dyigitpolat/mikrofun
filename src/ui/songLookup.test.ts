/** Unit tests for working out a song's title and artist from an uploaded file. */

import { describe, expect, it } from 'vitest';
import { buildUploadedSongMetadata, titleFromFileName } from './songLookup';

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
