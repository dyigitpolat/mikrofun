/**
 * Works out what song an uploaded file is, finds its lyrics, and turns saved PCM stems back
 * into playable buffers. Used by `SongImportController`.
 */

import type { CachedSongData, MediaFileInfo, TrackAudioBuffers } from '../audio';
import { cleanYouTubeTitle, detectScriptLanguageHint, lookupLyrics } from '../lyrics';
import type {
  LyricMatchCandidate,
  LyricMatchConfidence,
  LyricsTrack,
  SongMetadata,
} from '../types/karaoke';

/** Song metadata plus the best online lyrics match. */
export interface ResolvedMetadataAndLyrics {
  readonly metadata: SongMetadata;
  readonly lyrics: LyricsTrack;
  readonly lyricConfidence: LyricMatchConfidence;
  readonly lyricCandidates: readonly LyricMatchCandidate[];
}

/** Turn a file name into a human title: no extension, video ID, underscores, or track number. */
export function titleFromFileName(fileName: string): string {
  const base = fileName.replace(/\.[^.\s]{1,5}$/, '');
  const cleaned = base
    .replace(/\s*\[[A-Za-z0-9_-]{11}\]\s*$/, '')
    .replace(/_/g, ' ')
    .replace(/^\s*\d{1,3}\s*[.)-]\s*(?=\D)/, '')
    .replace(/\s+/g, ' ')
    .trim();
  return cleaned || base.trim() || fileName;
}

/** Build song metadata from embedded tags, falling back to `Artist - Title` in the file name. */
export function buildUploadedSongMetadata(
  songId: string,
  file: { readonly name: string; readonly type: string },
  info: MediaFileInfo,
  durationSec: number,
): SongMetadata {
  const rawTitle = info.title ?? titleFromFileName(file.name);
  // Music files are tagged like the lyrics database, so trust their tags as they are. Videos and
  // untagged files carry a video-style title (`Artist - Song (Official Video)`) that needs parsing.
  const { artist, title } =
    info.title && info.artist && !info.hasVideo
      ? { artist: info.artist, title: info.title }
      : cleanYouTubeTitle(rawTitle, info.artist);
  return {
    id: songId,
    title: title || rawTitle,
    artist,
    ...(info.album ? { album: info.album } : {}),
    durationSec,
    rawTitle,
    ...(info.coverUrl ? { thumbnailUrl: info.coverUrl } : {}),
    ...(info.hasVideo ? { videoType: file.type || 'video/mp4' } : {}),
  };
}

/** Look up synced lyrics for a song by its artist, title, and exact duration. */
export async function resolveSongLyrics(metadata: SongMetadata): Promise<ResolvedMetadataAndLyrics> {
  const lookup = await lookupLyrics({
    artist: metadata.artist,
    title: metadata.title,
    durationSec: metadata.durationSec,
    ...(metadata.rawTitle ? { youtubeTitle: metadata.rawTitle } : {}),
    ...(metadata.channelName ? { youtubeChannel: metadata.channelName } : {}),
    ...(metadata.youtubeVideoId ? { youtubeVideoId: metadata.youtubeVideoId } : {}),
  });
  const sampleText = lookup.track.lines.map((l) => l.text).join(' ') || metadata.title;
  return {
    metadata: { ...metadata, language: detectScriptLanguageHint(sampleText) },
    lyrics: lookup.track,
    lyricConfidence: lookup.confidence,
    lyricCandidates: lookup.candidates,
  };
}

/** Convert stereo Float32 OPFS PCM arrays into Web Audio `TrackAudioBuffers`. */
export async function materializeCachedBuffers(cached: CachedSongData): Promise<TrackAudioBuffers> {
  const ctx = new AudioContext({ latencyHint: 'interactive' });
  try {
    const length = Math.max(1, cached.instrumentalLeft.length);
    const instrumental = ctx.createBuffer(2, length, cached.sampleRate);
    instrumental.getChannelData(0).set(cached.instrumentalLeft);
    instrumental.getChannelData(1).set(cached.instrumentalRight);

    const vocals = ctx.createBuffer(2, length, cached.sampleRate);
    vocals.getChannelData(0).set(cached.vocalLeft);
    vocals.getChannelData(1).set(cached.vocalRight);
    return { instrumental, vocals };
  } finally {
    await ctx.close().catch(() => undefined);
  }
}
