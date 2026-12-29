/**
 * Reads a user-supplied audio or video file entirely in the browser: stable song ID, embedded
 * tags and cover art, and decoded 44.1 kHz stereo PCM ready for vocal separation.
 *
 * `decodeAudioData` is the only audio decoder every browser ships, but browsers disagree on
 * which *video containers* it accepts, and it needs the whole file in memory. So for videos we
 * first copy just the audio track into a plain audio file (no re-encoding) with Mediabunny,
 * which reads the file lazily, and hand that small file to the browser.
 */

import type { AudioCodec, Input, OutputFormat } from 'mediabunny';
import { MDX_SAMPLE_RATE } from './mdxStft';

/** Longest song accepted: decoded audio and stems are held uncompressed in memory. */
export const MAX_SONG_DURATION_SEC = 20 * 60;

const ID_SAMPLE_BYTES = 1024 * 1024;
const COVER_MAX_PX = 360;
const VIDEO_EXTENSION_RE = /\.(mp4|m4v|mov|webm|mkv|avi|ogv|3gp|ts|mts)$/i;

/** Descriptive details read from a media file without decoding it. */
export interface MediaFileInfo {
  readonly hasVideo: boolean;
  readonly title?: string;
  readonly artist?: string;
  readonly album?: string;
  readonly durationSec?: number;
  /** Small JPEG data URL of the embedded cover art, if any. */
  readonly coverUrl?: string;
}

/** Decoded stereo song audio. */
export interface DecodedSong {
  readonly left: Float32Array;
  readonly right: Float32Array;
  readonly sampleRate: number;
  readonly durationSec: number;
}

/** One separation window, in samples. */
export interface SongChunkSpan {
  readonly start: number;
  readonly end: number;
  readonly isLast: boolean;
}

/**
 * Derive a stable ID from the file's size and three 1 MiB samples of its content, so uploading
 * the same file again (even renamed) finds the already-prepared song.
 */
export async function computeFileSongId(file: Blob): Promise<string> {
  const mid = Math.max(0, Math.floor(file.size / 2 - ID_SAMPLE_BYTES / 2));
  const parts = [
    `${file.size}`,
    file.slice(0, ID_SAMPLE_BYTES),
    file.slice(mid, mid + ID_SAMPLE_BYTES),
    file.slice(Math.max(0, file.size - ID_SAMPLE_BYTES)),
  ];
  const digest = await crypto.subtle.digest('SHA-256', await new Blob(parts).arrayBuffer());
  const hex = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
  return `file-${hex.slice(0, 32)}`;
}

/**
 * Split a song into overlapping separation windows. A tail too short to crossfade on its own
 * is folded into the final window, so every seam gets the full `overlapSamples` crossfade.
 */
export function planSongChunks(
  totalSamples: number,
  windowSamples: number,
  overlapSamples: number,
): readonly SongChunkSpan[] {
  if (windowSamples < overlapSamples * 2) {
    throw new Error('windowSamples must be at least twice overlapSamples.');
  }
  const spans: SongChunkSpan[] = [];
  let start = 0;
  while (totalSamples - start > windowSamples + overlapSamples) {
    spans.push({ start, end: start + windowSamples, isLast: false });
    start += windowSamples - overlapSamples;
  }
  if (totalSamples > 0) {
    spans.push({ start, end: totalSamples, isLast: true });
  }
  return spans;
}

/** Read tags, cover art, duration, and whether the file has a video track. Never throws. */
export async function inspectMediaFile(file: File): Promise<MediaFileInfo> {
  const looksLikeVideo = file.type.startsWith('video/') || VIDEO_EXTENSION_RE.test(file.name);
  try {
    return await withMediaInput(file, async (input) => {
      const [tags, videoTrack, durationSec] = await Promise.all([
        input.getMetadataTags(),
        input.getPrimaryVideoTrack(),
        input.computeDuration(),
      ]);
      const cover = tags.images?.find((img) => img.kind === 'coverFront') ?? tags.images?.[0];
      const coverUrl = cover ? await shrinkCover(cover.data, cover.mimeType) : undefined;
      const title = tags.title?.trim();
      const artist = (tags.artist ?? tags.albumArtist)?.trim();
      const album = tags.album?.trim();
      return {
        hasVideo: videoTrack !== null,
        ...(title ? { title } : {}),
        ...(artist ? { artist } : {}),
        ...(album ? { album } : {}),
        ...(durationSec > 0 ? { durationSec } : {}),
        ...(coverUrl ? { coverUrl } : {}),
      };
    });
  } catch {
    // Unknown container: the browser may still be able to decode or show it.
    return { hasVideo: looksLikeVideo };
  }
}

/** Decode a file's audio to 44.1 kHz stereo (the separation model's native rate). */
export async function decodeSongFile(file: File, hasVideo: boolean): Promise<DecodedSong> {
  const readWhole = (): Promise<ArrayBuffer> => file.arrayBuffer();
  const readAudioTrack = (): Promise<ArrayBuffer> => extractAudioTrack(file);
  const attempts = hasVideo ? [readAudioTrack, readWhole] : [readWhole, readAudioTrack];

  for (const read of attempts) {
    try {
      const ctx = new OfflineAudioContext(2, 1, MDX_SAMPLE_RATE);
      return await toStereo(await ctx.decodeAudioData(await read()));
    } catch {
      // Try the next route before giving up.
    }
  }
  throw new Error(
    `This browser can't read the audio in "${file.name}". Try an MP3, M4A, WAV, or MP4 version.`,
  );
}

async function toStereo(buffer: AudioBuffer): Promise<DecodedSong> {
  let stereo = buffer;
  if (buffer.numberOfChannels > 2) {
    // Let Web Audio apply its standard surround downmix so centre-channel vocals are kept.
    const ctx = new OfflineAudioContext(2, buffer.length, buffer.sampleRate);
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    source.start();
    stereo = await ctx.startRendering();
  }
  const left = stereo.getChannelData(0);
  return {
    left,
    right: stereo.numberOfChannels > 1 ? stereo.getChannelData(1) : left,
    sampleRate: stereo.sampleRate,
    durationSec: stereo.duration,
  };
}

/** Copy a file's main audio track into a standalone audio file, without re-encoding if possible. */
async function extractAudioTrack(file: File): Promise<ArrayBuffer> {
  const mb = await import('mediabunny');
  return withMediaInput(file, async (input) => {
    const track = await input.getPrimaryAudioTrack();
    if (!track) {
      throw new Error('No audio track.');
    }
    const target = new mb.BufferTarget();
    const output = new mb.Output({ format: pickAudioFormat(mb, await track.getCodec()), target });
    const conversion = await mb.Conversion.init({
      input,
      output,
      tracks: 'primary',
      video: { discard: true },
      tags: {},
      showWarnings: false,
    });
    if (!conversion.isValid) {
      throw new Error('Audio track cannot be extracted.');
    }
    await conversion.execute();
    if (!target.buffer) {
      throw new Error('Audio track is empty.');
    }
    return target.buffer;
  });
}

function pickAudioFormat(mb: typeof import('mediabunny'), codec: AudioCodec | null): OutputFormat {
  switch (codec) {
    case 'aac':
      return new mb.Mp4OutputFormat();
    case 'mp3':
      return new mb.Mp3OutputFormat();
    case 'opus':
    case 'vorbis':
      return new mb.OggOutputFormat();
    case 'flac':
      return new mb.FlacOutputFormat();
    default:
      return new mb.WavOutputFormat();
  }
}

/** Open `file` with Mediabunny (loaded on demand) and always release it afterwards. */
async function withMediaInput<T>(file: File, use: (input: Input) => Promise<T>): Promise<T> {
  const { ALL_FORMATS, BlobSource, Input: MediaInput } = await import('mediabunny');
  const input = new MediaInput({ formats: ALL_FORMATS, source: new BlobSource(file) });
  try {
    return await use(input);
  } finally {
    input.dispose();
  }
}

/** Downscale cover art so it can be stored in the saved song's JSON metadata. */
async function shrinkCover(data: Uint8Array, mimeType: string): Promise<string | undefined> {
  try {
    const bitmap = await createImageBitmap(new Blob([data.slice()], { type: mimeType }));
    const scale = Math.min(1, COVER_MAX_PX / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    canvas.getContext('2d')?.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    return canvas.toDataURL('image/jpeg', 0.8);
  } catch {
    return undefined;
  }
}
