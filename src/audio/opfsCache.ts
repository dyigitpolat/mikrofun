/**
 * Origin Private File System (OPFS) cache for separated karaoke stems and metadata.
 *
 * Why OPFS instead of IndexedDB or Cache API:
 * Storing raw Float32 stereo PCM stems (~30-60 MB per 4-minute song) in OPFS avoids
 * structured-clone RAM spikes and lets cached songs reload instantly on subsequent visits.
 * Gracefully degrades to a safe no-op in private browsing or non-OPFS test environments.
 */

import type { TrackAudioBuffers } from './playbackEngine';
import type { OpfsWriteRequest, OpfsWriteResponse } from './opfsWriter.worker';
import type {
  CachedSongEntry,
  LyricsTrack,
  NoteBar,
  SeparationModelId,
  SongMetadata,
} from '../types/karaoke';

const ROOT_DIR_NAME = 'karaoke-songs-v1';
const META_FILE = 'meta.json';
const INST_FILE = 'instrumental.f32';
const VOC_FILE = 'vocals.f32';
const VIDEO_FILE = 'video.bin';
const BYTES_PER_STEREO_SAMPLE = 8;
const STEM_BLOCK_SAMPLES = 1 << 19;

/** Narrow extension covering OPFS directory iteration under standard TS DOM libs. */
interface IterableDirectoryHandle extends FileSystemDirectoryHandle {
  values?(): AsyncIterableIterator<FileSystemHandle>;
}

/** Payload persisted into OPFS for a single separated song. */
export interface CachedSongSaveInput {
  readonly metadata: SongMetadata;
  readonly modelId: SeparationModelId;
  readonly sampleRate: number;
  readonly instrumentalLeft: Float32Array;
  readonly instrumentalRight: Float32Array;
  readonly vocalLeft: Float32Array;
  readonly vocalRight: Float32Array;
  readonly lyrics?: LyricsTrack;
  readonly pitchBars?: readonly NoteBar[];
}

/** Full payload restored from OPFS for instant karaoke playback. */
export interface CachedSongData {
  readonly entry: CachedSongEntry;
  readonly buffers: TrackAudioBuffers;
  readonly lyrics?: LyricsTrack;
  readonly pitchBars?: readonly NoteBar[];
  /** The uploaded video, for the stage backdrop. */
  readonly video?: Blob;
}

interface StoredMetaEnvelope {
  readonly entry: CachedSongEntry;
  readonly sampleRate: number;
  readonly numSamples: number;
  readonly lyrics?: LyricsTrack;
  readonly pitchBars?: readonly NoteBar[];
}

/** Build a filesystem-safe OPFS directory key from a song/video ID and optional model ID. */
export function buildCacheKey(videoId: string, modelId?: SeparationModelId): string {
  const safeId = videoId.replace(/[^A-Za-z0-9_-]/g, '_');
  if (!modelId) {
    return safeId;
  }
  const safeModel = modelId.replace(/[^A-Za-z0-9_-]/g, '_');
  return `${safeId}__${safeModel}`;
}

/** Interleave two channels into one binary blob, in blocks so the copies stay short-lived. */
function interleavedBlob(left: Float32Array, right: Float32Array): Blob {
  const total = Math.min(left.length, right.length);
  const parts: Blob[] = [];
  for (let start = 0; start < total; start += STEM_BLOCK_SAMPLES) {
    const n = Math.min(STEM_BLOCK_SAMPLES, total - start);
    const block = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      block[i * 2] = left[start + i] ?? 0;
      block[i * 2 + 1] = right[start + i] ?? 0;
    }
    parts.push(new Blob([block]));
  }
  return new Blob(parts);
}

/** Read a stored stem straight into a playable buffer, in blocks. */
async function readStem(
  dir: FileSystemDirectoryHandle,
  name: string,
  sampleRate: number
): Promise<AudioBuffer> {
  const file = await (await dir.getFileHandle(name)).getFile();
  const total = Math.floor(file.size / BYTES_PER_STEREO_SAMPLE);
  const buffer = new AudioBuffer({ numberOfChannels: 2, length: Math.max(1, total), sampleRate });
  const left = buffer.getChannelData(0);
  const right = buffer.getChannelData(1);
  for (let start = 0; start < total; start += STEM_BLOCK_SAMPLES) {
    const end = Math.min(total, start + STEM_BLOCK_SAMPLES);
    const bytes = await file
      .slice(start * BYTES_PER_STEREO_SAMPLE, end * BYTES_PER_STEREO_SAMPLE)
      .arrayBuffer();
    const block = new Float32Array(bytes);
    for (let i = 0; i < end - start; i++) {
      left[start + i] = block[i * 2] ?? 0;
      right[start + i] = block[i * 2 + 1] ?? 0;
    }
  }
  return buffer;
}

/** Write one file inside `songDir` (`<rootName>/<cacheKey>/<name>`) and return its size in bytes. */
async function writeFile(
  rootName: string,
  songDir: FileSystemDirectoryHandle,
  name: string,
  data: Blob
): Promise<number> {
  const fileHandle = await songDir.getFileHandle(name, { create: true });
  if (typeof fileHandle.createWritable !== 'function') {
    await writeFileInWorker({ directories: [rootName, songDir.name], name, data });
    return data.size;
  }
  const writable = await fileHandle.createWritable();
  try {
    await writable.write(data);
  } catch (error) {
    await writable.abort().catch(() => undefined);
    throw error;
  }
  await writable.close();
  return data.size;
}

function writeFileInWorker(request: OpfsWriteRequest): Promise<void> {
  const worker = new Worker(new URL('./opfsWriter.worker.ts', import.meta.url), { type: 'module' });
  return new Promise<void>((resolve, reject) => {
    worker.onmessage = (event: MessageEvent<OpfsWriteResponse>) => {
      if (event.data === null) resolve();
      else reject(new Error(event.data));
    };
    worker.onerror = (event) => reject(new Error(event.message || 'Storage worker failed.'));
    worker.postMessage(request);
  }).finally(() => worker.terminate());
}

async function getFileIfExists(dir: FileSystemDirectoryHandle, name: string): Promise<File | null> {
  try {
    return await (await dir.getFileHandle(name)).getFile();
  } catch {
    return null;
  }
}

async function readBinaryFile(dir: FileSystemDirectoryHandle, name: string): Promise<ArrayBuffer> {
  const fileHandle = await dir.getFileHandle(name);
  const file = await fileHandle.getFile();
  return file.arrayBuffer();
}

/**
 * Browser OPFS storage manager for separated stereo stems and companion JSON artifacts.
 */
export class SongOpfsCache {
  private readonly rootName: string;
  /** Writes run one at a time: overlapping saves of the same song would corrupt or reject. */
  private writeQueue: Promise<unknown> = Promise.resolve();

  constructor(rootName: string = ROOT_DIR_NAME) {
    this.rootName = rootName;
  }

  /** Return `true` when browser OPFS (`navigator.storage.getDirectory`) is available. */
  async isAvailable(): Promise<boolean> {
    return (await this.openRootDir(true)) !== null;
  }

  private async openRootDir(create: boolean): Promise<IterableDirectoryHandle | null> {
    if (
      typeof navigator === 'undefined' ||
      typeof navigator.storage === 'undefined' ||
      typeof navigator.storage.getDirectory !== 'function'
    ) {
      return null;
    }
    try {
      const storageRoot = await navigator.storage.getDirectory();
      const dir = await storageRoot.getDirectoryHandle(this.rootName, { create });
      return dir as IterableDirectoryHandle;
    } catch {
      return null;
    }
  }

  /** Save separated stereo stems + optional lyrics & pitch bars into OPFS. */
  saveSong(input: CachedSongSaveInput): Promise<CachedSongEntry | null> {
    return this.enqueueWrite(() => this.writeSong(input));
  }

  /**
   * Store the uploaded video next to an already-saved song so replays keep their backdrop.
   * Returns `false` when there is no room or no storage; the song itself is unaffected.
   */
  saveVideo(songId: string, modelId: SeparationModelId, video: Blob): Promise<boolean> {
    return this.enqueueWrite(async () => {
      const root = await this.openRootDir(false);
      if (!root) {
        return false;
      }
      try {
        const songDir = await root.getDirectoryHandle(buildCacheKey(songId, modelId));
        try {
          await writeFile(this.rootName, songDir, VIDEO_FILE, video);
          return true;
        } catch {
          await songDir.removeEntry(VIDEO_FILE).catch(() => undefined);
          return false;
        }
      } catch {
        return false;
      }
    });
  }

  /**
   * Replace the lyrics and melody bars of a saved song without rewriting its audio.
   * Returns `false` when the song is not saved.
   */
  updateLyrics(
    songId: string,
    modelId: SeparationModelId,
    lyrics: LyricsTrack,
    pitchBars: readonly NoteBar[]
  ): Promise<boolean> {
    return this.enqueueWrite(async () => {
      const root = await this.openRootDir(false);
      const songDir = await root
        ?.getDirectoryHandle(buildCacheKey(songId, modelId))
        .catch(() => null);
      const envelope = songDir ? await this.readMetaEnvelope(songDir) : null;
      if (!songDir || !envelope) {
        return false;
      }
      const updated: StoredMetaEnvelope = {
        ...envelope,
        entry: {
          ...envelope.entry,
          cachedAtMs: Date.now(),
          hasPitchBars: pitchBars.length > 0,
          hasLyrics: lyrics.lines.length > 0 || lyrics.plainLyrics.length > 0,
        },
        lyrics,
        pitchBars,
      };
      await writeFile(this.rootName, songDir, META_FILE, new Blob([JSON.stringify(updated)]));
      return true;
    });
  }

  private enqueueWrite<T>(write: () => Promise<T>): Promise<T> {
    const result = this.writeQueue.then(write);
    this.writeQueue = result.catch(() => undefined);
    return result;
  }

  private async writeSong(input: CachedSongSaveInput): Promise<CachedSongEntry | null> {
    const root = await this.openRootDir(true);
    if (!root) {
      return null;
    }

    const cacheKey = buildCacheKey(input.metadata.id, input.modelId);
    const songDir = await root.getDirectoryHandle(cacheKey, { create: true });

    const numSamples = Math.min(input.instrumentalLeft.length, input.vocalLeft.length);

    // One stem at a time: each interleaved copy is as large as the stem itself.
    const instBytes = await writeFile(
      this.rootName,
      songDir,
      INST_FILE,
      interleavedBlob(input.instrumentalLeft, input.instrumentalRight)
    );
    const vocBytes = await writeFile(
      this.rootName,
      songDir,
      VOC_FILE,
      interleavedBlob(input.vocalLeft, input.vocalRight)
    );

    const provisionalEntry: CachedSongEntry = {
      cacheKey,
      metadata: input.metadata,
      modelId: input.modelId,
      cachedAtMs: Date.now(),
      totalBytes: instBytes + vocBytes,
      durationSec: input.sampleRate > 0 ? numSamples / input.sampleRate : input.metadata.durationSec,
      hasPitchBars: Boolean(input.pitchBars && input.pitchBars.length > 0),
      hasLyrics: Boolean(input.lyrics && (input.lyrics.lines.length > 0 || input.lyrics.plainLyrics)),
    };

    const envelope: StoredMetaEnvelope = {
      entry: provisionalEntry,
      sampleRate: input.sampleRate,
      numSamples,
      ...(input.lyrics ? { lyrics: input.lyrics } : {}),
      ...(input.pitchBars ? { pitchBars: input.pitchBars } : {}),
    };
    const metaBytes = await writeFile(
      this.rootName,
      songDir,
      META_FILE,
      new Blob([JSON.stringify(envelope)])
    );

    const finalEntry: CachedSongEntry = {
      ...provisionalEntry,
      totalBytes: instBytes + vocBytes + metaBytes,
    };
    return finalEntry;
  }

  /** List all cached song entries sorted newest-first. */
  async listCachedSongs(): Promise<CachedSongEntry[]> {
    const root = await this.openRootDir(false);
    if (!root || typeof root.values !== 'function') {
      return [];
    }

    const entries: CachedSongEntry[] = [];
    for await (const handle of root.values()) {
      if (handle.kind !== 'directory') {
        continue;
      }
      const meta = await this.readMetaEnvelope(handle as FileSystemDirectoryHandle);
      if (meta) {
        const video = await getFileIfExists(handle as FileSystemDirectoryHandle, VIDEO_FILE);
        entries.push({ ...meta.entry, totalBytes: meta.entry.totalBytes + (video?.size ?? 0) });
      }
    }
    return entries.sort((a, b) => b.cachedAtMs - a.cachedAtMs);
  }

  /** Check whether any cached separation entry exists for `videoId` (and optional `modelId`). */
  async hasSong(videoId: string, modelId?: SeparationModelId): Promise<boolean> {
    const key = await this.findMatchingKey(videoId, modelId);
    return key !== null;
  }

  /** Load full stereo stems and metadata for `videoId` (most recent model if `modelId` omitted). */
  async loadSong(videoId: string, modelId?: SeparationModelId): Promise<CachedSongData | null> {
    const root = await this.openRootDir(false);
    if (!root) {
      return null;
    }
    const cacheKey = await this.findMatchingKey(videoId, modelId);
    if (!cacheKey) {
      return null;
    }

    try {
      const songDir = await root.getDirectoryHandle(cacheKey);
      const envelope = await this.readMetaEnvelope(songDir);
      if (!envelope) {
        return null;
      }
      const video = await getFileIfExists(songDir, VIDEO_FILE);
      const instrumental = await readStem(songDir, INST_FILE, envelope.sampleRate);
      const vocals = await readStem(songDir, VOC_FILE, envelope.sampleRate);

      return {
        entry: envelope.entry,
        buffers: { instrumental, vocals },
        ...(envelope.lyrics ? { lyrics: envelope.lyrics } : {}),
        ...(envelope.pitchBars ? { pitchBars: envelope.pitchBars } : {}),
        ...(video && video.size > 0
          ? { video: video.slice(0, video.size, envelope.entry.metadata.videoType) }
          : {}),
      };
    } catch {
      return null;
    }
  }

  /** Delete all cached entries matching `videoId` or an exact `cacheKey`. */
  async deleteSong(videoIdOrCacheKey: string): Promise<boolean> {
    const root = await this.openRootDir(false);
    if (!root) {
      return false;
    }
    let deleted = false;
    const entries = await this.listCachedSongs();
    for (const item of entries) {
      if (item.cacheKey === videoIdOrCacheKey || item.metadata.id === videoIdOrCacheKey) {
        try {
          await root.removeEntry(item.cacheKey, { recursive: true });
          deleted = true;
        } catch {
          // Ignore individual removal failures.
        }
      }
    }
    return deleted;
  }

  private async findMatchingKey(
    videoId: string,
    modelId?: SeparationModelId
  ): Promise<string | null> {
    const root = await this.openRootDir(false);
    if (!root) {
      return null;
    }
    if (modelId) {
      const exactKey = buildCacheKey(videoId, modelId);
      try {
        await root.getDirectoryHandle(exactKey);
        return exactKey;
      } catch {
        return null;
      }
    }
    const all = await this.listCachedSongs();
    const found = all.find((item) => item.metadata.id === videoId || item.cacheKey === videoId);
    return found ? found.cacheKey : null;
  }

  private async readMetaEnvelope(
    songDir: FileSystemDirectoryHandle
  ): Promise<StoredMetaEnvelope | null> {
    try {
      const buf = await readBinaryFile(songDir, META_FILE);
      const text = new TextDecoder().decode(buf);
      const parsed: unknown = JSON.parse(text);
      if (typeof parsed !== 'object' || parsed === null) {
        return null;
      }
      return parsed as StoredMetaEnvelope;
    } catch {
      return null;
    }
  }
}
