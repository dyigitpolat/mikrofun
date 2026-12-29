/** Works out what song an uploaded file is and finds its lyrics. Used by `SongImportController`. */

import type { MediaFileInfo } from '../audio';
import {
  cleanYouTubeTitle,
  createManualLyricsTrack,
  detectScriptLanguageHint,
  fetchLyricsIdentity,
  isSameSong,
  lookupLyrics,
} from '../lyrics';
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
  /** True when the lyrics service could not be reached, so nothing was found *yet*. */
  readonly incomplete: boolean;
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

/** Whether a track actually says anything (failed lookups produce an empty track). */
export function hasLyricText(track: LyricsTrack | null | undefined): track is LyricsTrack {
  return Boolean(track && (track.lines.length > 0 || track.plainLyrics.trim().length > 0));
}

/**
 * Find the lyrics for a song: online by artist, title, and exact duration, or from the file's own
 * tags (`embedded`) when those are the safer choice.
 */
export async function resolveSongLyrics(
  metadata: SongMetadata,
  embedded?: string,
): Promise<ResolvedMetadataAndLyrics> {
  const online = await lookupLyrics({
    artist: metadata.artist,
    title: metadata.title,
    durationSec: metadata.durationSec,
    ...(metadata.rawTitle ? { youtubeTitle: metadata.rawTitle } : {}),
    ...(metadata.channelName ? { youtubeChannel: metadata.channelName } : {}),
    ...(metadata.youtubeVideoId ? { youtubeVideoId: metadata.youtubeVideoId } : {}),
  });
  const own = embedded ? createManualLyricsTrack(embedded, metadata.durationSec) : null;
  const useOwn =
    hasLyricText(own) && online.confidence !== 'high' && (own.isSynced || !online.track.isSynced);
  const lyrics = useOwn ? own : online.track;
  const sampleText = lyrics.lines.map((l) => l.text).join(' ') || metadata.title;
  return {
    metadata: { ...metadata, language: detectScriptLanguageHint(sampleText) },
    lyrics,
    lyricConfidence: useOwn ? 'high' : online.confidence,
    lyricCandidates: online.candidates,
    incomplete: !useOwn && online.incomplete === true,
  };
}

/** Whether automatically matched lyrics are filed under a different song than `metadata`. */
export async function isFromAnotherSong(metadata: SongMetadata, lyrics: LyricsTrack): Promise<boolean> {
  if (lyrics.source !== 'lrclib' || lyrics.confirmedByUser || lyrics.lrclibId === undefined) {
    return false;
  }
  try {
    // Lyrics saved before the artist and title were recorded have to be looked up by ID.
    const matched =
      lyrics.matchedTitle !== undefined
        ? { artist: lyrics.matchedArtist ?? '', title: lyrics.matchedTitle }
        : await fetchLyricsIdentity(lyrics.lrclibId);
    return matched !== null && !isSameSong(metadata, matched);
  } catch {
    return false;
  }
}
