/**
 * Turns an uploaded audio or video file into a karaoke song, entirely in the browser.
 *
 * Pipeline (Read -> Separate -> Sync -> Sing):
 * 1. **Background model preload (`preloadModel`)** warms up `ChunkSeparator` on app startup,
 *    deduplicating `(modelId, modelUrl)` so an upload reuses the initialized model in 0 ms.
 * 2. **Instant replay**: a content hash of the file finds songs that were already prepared.
 * 3. **Read**: decode the file and read its tags; look up lyrics in parallel with the rest.
 * 4. **Separate**: remove vocals window by window, building stems and extracting melody bars.
 *    **"Stop & Sing Now"** ends this early and keeps the part that is ready.
 * 5. **Sync & save**: auto-sync or drift-correct the lyrics and store everything in OPFS.
 */

import {
  ChunkSeparator,
  DEFAULT_MDX_VOC_FT_URL,
  DEFAULT_ROFORMER_URL,
  MAX_SONG_DURATION_SEC,
  MDX_DEFAULT_OVERLAP,
  MDX_SAMPLE_RATE,
  MDX_TRIM,
  StemBuilder,
  SongOpfsCache,
  computeFileSongId,
  decodeSongFile,
  detectDevice,
  downsampleStereoTo16kMono,
  inspectMediaFile,
  isWebGpuAvailable,
  mdxWindowSamples,
  planSongChunks,
  type CachedSongData,
  type SeparatorStatus,
  type TrackAudioBuffers,
} from '../audio';
import {
  alignLyricsTrackWithCtcModel,
  applyOffsetToTrack,
  autoSyncPlainLyricsToVocals,
  detectLyricsDrift,
  findFirstVocalOnsetSec,
  shouldApplyAutoDriftShift,
  type CtcAlignProgress,
} from '../lyrics';
import { DEFAULT_OFFLINE_CLARITY_MIN, extractMelodyFromVocalStem } from '../pitch';
import type {
  CachedSongEntry,
  ImportStatus,
  LyricMatchCandidate,
  LyricMatchConfidence,
  LyricsTrack,
  ModelLoadProgress,
  NoteBar,
  SeparationModelId,
  SongMetadata,
} from '../types/karaoke';
import { formatTime } from './formatters';
import {
  buildUploadedSongMetadata,
  hasLyricText,
  isFromAnotherSong,
  resolveSongLyrics,
} from './songLookup';
import {
  describeImportMessage,
  resolveImportStageStep,
  type BackgroundModelStatus,
  type ImportStageStep,
} from './statusFormatter';

const CHUNK_OVERLAP_SEC = 1.5;
/** RoFormer processes 8 s at a time, so one window is exactly one model run. */
const ROFORMER_CHUNK_SEC = 8.0;
const MDX_TARGET_CHUNK_SEC = 10;
/** Separation can finish before a slow lyrics server answers; never hold the song longer than this. */
const LYRICS_WAIT_LIMIT_MS = 15_000;

/** Observable UI snapshot for the 5-step import HUD. */
export interface ImportSnapshot {
  readonly active: boolean;
  readonly status: ImportStatus;
  readonly message: string;
  readonly separatedSec: number;
  readonly modelId: SeparationModelId;
  readonly isPreviewDsp: boolean;
  readonly modelProgress?: ModelLoadProgress;
  readonly stageStep?: ImportStageStep;
  readonly modelReady?: boolean;
  readonly lyricsReady?: boolean;
  readonly fileReady?: boolean;
  readonly totalDurationSec?: number;
  readonly remainingSec?: number;
  readonly provider?: 'webgpu' | 'wasm' | 'dsp';
  readonly errorMessage?: string;
  readonly aiSyncProgress?: {
    readonly message: string;
    readonly percent: number;
    readonly indeterminate: boolean;
  } | null;
}

/** Separated stems, synced lyrics, pitch bars, and OPFS record ready for instant karaoke playback. */
export interface PreparedSong {
  readonly metadata: SongMetadata;
  readonly buffers: TrackAudioBuffers;
  readonly lyrics: LyricsTrack | null;
  readonly bars: readonly NoteBar[];
  readonly modelId: SeparationModelId;
  readonly savedEntry: CachedSongEntry | null;
  readonly autoSyncedPlainLyrics: boolean;
}

/** Create a clean idle snapshot for initial UI controller state. */
export function createIdleImportSnapshot(): ImportSnapshot {
  return {
    active: false,
    status: 'idle',
    message: '',
    separatedSec: 0,
    modelId: 'dsp-midside',
    isPreviewDsp: true,
  };
}

/** Callbacks allowing `KaraokeAppController` to react cleanly to import events. */
export interface SongImportCallbacks {
  readonly onSnapshot: (snapshot: ImportSnapshot) => void;
  readonly onBackgroundModelStatus?: (status: BackgroundModelStatus) => void;
  /** The file was read: show its title and, for videos, its picture. */
  readonly onFileRead: (metadata: SongMetadata, video: Blob | null) => void;
  readonly onMetadataAndLyrics: (
    metadata: SongMetadata,
    lyrics: LyricsTrack,
    lyricConfidence?: LyricMatchConfidence,
    lyricCandidates?: readonly LyricMatchCandidate[],
  ) => void;
  readonly onCachedSongLoaded: (
    metadata: SongMetadata,
    buffers: TrackAudioBuffers,
    lyrics: LyricsTrack | null,
    bars: readonly NoteBar[],
    modelId: SeparationModelId,
    video: Blob | null,
  ) => void;
  readonly onSongPrepared: (song: PreparedSong) => void;
  readonly onSavedSongsChanged: () => void;
  readonly onNoteBarsUpdated: (bars: readonly NoteBar[]) => void;
  readonly onToast: (message: string, tone: 'info' | 'warning' | 'error' | 'success') => void;
}

/** Orchestrates background model preload, instant replay, and file import. */
export class SongImportController {
  private readonly separator = new ChunkSeparator();
  private readonly device = detectDevice();

  private stems: StemBuilder | null = null;
  private activeMetadata: SongMetadata | null = null;
  private activeLyrics: LyricsTrack | null = null;
  private accumulatedBars: NoteBar[] = [];
  private activeModelId: SeparationModelId = 'dsp-midside';
  private activeProvider: 'webgpu' | 'wasm' | 'dsp' = 'dsp';
  private isPreviewDsp = true;
  private separatedDurationSec = 0;
  private songDurationSec = 0;
  private separationStartedAtMs = 0;
  private importing = false;
  private finishEarlyRequested = false;
  /** Bumped whenever an import starts or is cancelled; stale async work checks it and stops. */
  private sessionSeq = 0;

  // Deduplicated model initialization state across background preload and imports
  private initializedModelKey: string | null = null;
  private inFlightModelKey: string | null = null;
  private inFlightModelPromise: Promise<SeparatorStatus> | null = null;
  private modelReady = false;
  /** Pending unload; a new model must not start loading until it is done. */
  private modelRelease: Promise<void> = Promise.resolve();
  private lyricsReady = false;
  private advancedSeparationEnabled = false;
  private aiPrecisionSyncEnabled = false;
  private step5AiSyncAbort: AbortController | null = null;
  private melodyClarityMin = DEFAULT_OFFLINE_CLARITY_MIN;
  private pendingPlainLyrics: string | null = null;
  private manualLyricsOverride: LyricsTrack | null = null;
  private lastEmittedStatus: ImportStatus = 'idle';
  private lastEmittedMessage = '';
  private lastModelProgress: ModelLoadProgress | undefined = undefined;

  public constructor(
    private readonly cache: SongOpfsCache,
    private readonly callbacks: SongImportCallbacks,
  ) {}

  /** Update whether Step 5 AI Precision Sync runs automatically on plain lyrics after separation. */
  public setAiPrecisionSyncEnabled(enabled: boolean): void {
    this.aiPrecisionSyncEnabled = enabled;
  }

  /** Update the offline melody pitch clarity threshold (`0.40..0.85`) used for new songs. */
  public setMelodyClarityMin(value: number): void {
    if (!Number.isFinite(value)) return;
    this.melodyClarityMin = Math.max(0.4, Math.min(0.85, Math.round(value * 100) / 100));
  }

  /** Store user-pasted plain lyrics to auto-sync against the vocal stem when separation finishes. */
  public setPendingPlainLyrics(plainText: string | null): void {
    this.pendingPlainLyrics = plainText && plainText.trim() ? plainText.trim() : null;
    if (this.pendingPlainLyrics) {
      this.manualLyricsOverride = null;
    }
  }

  /** Store an explicit user-applied synced lyrics track so the import saves it with the song. */
  public setManualLyricsOverride(track: LyricsTrack | null): void {
    this.manualLyricsOverride = track;
    if (track?.isSynced) {
      this.pendingPlainLyrics = null;
      this.activeLyrics = track;
    }
  }

  /**
   * Warm up the separation model quietly in the background before any file is chosen.
   * Safe to call repeatedly: deduplicates identical `(modelId, modelUrl)` pairs in 0 ms.
   */
  public async preloadModel(optionalOnnxModelUrl?: string, advancedSeparation = false): Promise<void> {
    if (this.importing) {
      // Swapping models now would tear down the one in use; the next import loads the new choice.
      return;
    }
    this.advancedSeparationEnabled = advancedSeparation;
    if (this.device.isIos) {
      // Holding the model while nothing is being prepared costs memory iOS may not have to spare.
      return;
    }
    try {
      await this.ensureSeparatorInitialized(optionalOnnxModelUrl, false, this.sessionSeq);
    } catch {
      // Non-fatal during background warmup; an import reports any error explicitly if needed.
    }
  }

  /** Prepare a song from an uploaded audio or video file (instant if it was prepared before). */
  public async startFromFile(
    file: File,
    optionalOnnxModelUrl?: string,
    advancedSeparation = false,
  ): Promise<void> {
    this.cancelImport();
    const mySession = this.sessionSeq;
    const isStale = (): boolean => mySession !== this.sessionSeq;
    this.importing = true;
    this.advancedSeparationEnabled = advancedSeparation;
    this.manualLyricsOverride = null;
    this.pendingPlainLyrics = null;
    this.activeLyrics = null;
    this.activeMetadata = null;
    this.accumulatedBars = [];
    if (this.device.isIos) this.modelReady = false;

    try {
      this.emitStatus('reading-file', `Reading "${file.name}"…`);

      const songId = await computeFileSongId(file);
      if (isStale()) return;
      const cached = await this.cache.loadSong(songId);
      if (isStale()) return;
      // A song that was stopped early only holds its beginning, so prepare it again in full.
      if (cached && cached.entry.metadata.fullDurationSec === undefined) {
        this.openCachedSong(cached, mySession);
        return;
      }

      const prepared = await this.readAndSeparate(file, songId, optionalOnnxModelUrl, mySession);
      if (!prepared || isStale()) return;

      this.emitStatus('syncing', 'Finishing up & syncing lyrics…');
      await prepared.lyricsSettled;
      if (isStale()) return;
      await this.finishSong(prepared.hasVideo ? file : null, mySession);
    } catch (err) {
      if (isStale()) return;
      const msg = err instanceof Error ? err.message : 'That file could not be prepared.';
      this.callbacks.onToast(msg, 'error');
      this.emitStatus('error', msg, { errorMessage: msg });
    } finally {
      if (!isStale()) {
        this.importing = false;
        this.stems = null;
        void this.releaseIdleModel();
      }
    }
  }

  /** Decode the file and separate it into `this.stems`. Returns `null` if cancelled meanwhile. */
  private async readAndSeparate(
    file: File,
    songId: string,
    optionalOnnxModelUrl: string | undefined,
    mySession: number,
  ): Promise<{ readonly hasVideo: boolean; readonly lyricsSettled: Promise<void> } | null> {
    const isStale = (): boolean => mySession !== this.sessionSeq;
    const info = await inspectMediaFile(file);
    if (isStale()) return null;
    assertSupportedDuration(info.durationSec);
    const song = await decodeSongFile(file, info.hasVideo);
    if (isStale()) return null;
    assertSupportedDuration(song.duration);

    const metadata = buildUploadedSongMetadata(songId, file, info, song.duration);
    this.activeMetadata = metadata;
    this.songDurationSec = song.duration;
    this.callbacks.onFileRead(metadata, info.hasVideo ? file : null);
    const lyricsSettled = this.findLyrics(metadata, mySession, info.lyrics);

    await this.modelRelease;
    await this.ensureSeparatorInitialized(optionalOnnxModelUrl, true, mySession);
    if (isStale()) {
      if (!this.importing) void this.releaseIdleModel();
      return null;
    }
    if (this.activeProvider === 'wasm') {
      this.callbacks.onToast(this.explainSlowMode(), 'warning');
    }
    await this.separateSong(song, isStale);
    if (isStale()) return null;
    await this.releaseIdleModel();
    return { hasVideo: info.hasVideo, lyricsSettled };
  }

  private explainSlowMode(): string {
    const problem = this.separator.getStatus().note;
    if (problem) {
      return `The GPU could not start, so this will be slow. (${problem.slice(0, 140)})`;
    }
    return this.device.isIos
      ? 'No GPU access, so this will be slow. Updating to iOS 26 or newer makes it much faster.'
      : 'This browser offers no GPU access, so this will be slow.';
  }

  /** On iOS, unload the model whenever it is not in use; the next song reloads it from cache. */
  private async releaseIdleModel(): Promise<void> {
    const inUse = this.importing && this.inFlightModelPromise !== null;
    if (!this.device.isIos || inUse || !this.separator.getStatus().initialized) return;
    this.initializedModelKey = null;
    this.modelRelease = this.separator.dispose();
    await this.modelRelease;
  }

  /** End separation after the current window and sing with the part that is ready. */
  public finishEarly(): void {
    if (this.importing && this.separatedDurationSec > 0) {
      this.finishEarlyRequested = true;
      this.emitStatus('separating', 'Stopping after this part…');
    }
  }

  /** Cancel any import in progress and hide its HUD. */
  public cancelImport(): void {
    this.sessionSeq += 1;
    this.step5AiSyncAbort?.abort();
    this.step5AiSyncAbort = null;
    this.importing = false;
    this.finishEarlyRequested = false;
    this.stems = null;
    this.separatedDurationSec = 0;
    this.songDurationSec = 0;
    this.lyricsReady = false;
    this.emitStatus('idle', '');
    void this.releaseIdleModel();
  }

  public async loadFromCache(songIdOrKey: string): Promise<void> {
    const cached = await this.cache.loadSong(songIdOrKey);
    if (!cached) {
      this.callbacks.onToast('Saved song could not be loaded from browser storage.', 'error');
      return;
    }
    this.cancelImport();
    this.manualLyricsOverride = null;
    this.pendingPlainLyrics = null;
    this.openCachedSong(cached, this.sessionSeq);
  }

  public async dispose(): Promise<void> {
    this.cancelImport();
    this.manualLyricsOverride = null;
    this.pendingPlainLyrics = null;
    this.activeLyrics = null;
    this.initializedModelKey = null;
    this.inFlightModelKey = null;
    this.inFlightModelPromise = null;
    this.modelReady = false;
    await this.separator.dispose();
  }

  private openCachedSong(cached: CachedSongData, mySession: number): void {
    const { metadata, modelId, durationSec } = cached.entry;
    this.activeLyrics = cached.lyrics ?? null;
    this.emitStatus('idle', '');
    this.callbacks.onCachedSongLoaded(
      metadata,
      cached.buffers,
      cached.lyrics ?? null,
      cached.pitchBars ?? [],
      modelId,
      cached.video ?? null,
    );
    const wholeSong = { ...metadata, durationSec: metadata.fullDurationSec ?? durationSec };
    if (hasLyricText(cached.lyrics)) {
      void this.replaceWrongLyrics(wholeSong, cached.lyrics, mySession);
    } else {
      void this.findLyrics(wholeSong, mySession);
    }
  }

  /** Earlier versions could save another artist's lyrics with a song; swap those for the right ones. */
  private async replaceWrongLyrics(
    metadata: SongMetadata,
    saved: LyricsTrack,
    mySession: number,
  ): Promise<void> {
    if (!(await isFromAnotherSong(metadata, saved))) return;
    const found = await resolveSongLyrics(metadata).catch(() => null);
    if (mySession !== this.sessionSeq || !found || !hasLyricText(found.lyrics)) return;
    if (await isFromAnotherSong(metadata, found.lyrics)) return;
    this.callbacks.onMetadataAndLyrics(
      found.metadata,
      found.lyrics,
      found.lyricConfidence,
      found.lyricCandidates,
    );
    this.callbacks.onToast('The saved lyrics belonged to another song, so they were replaced.', 'info');
  }

  /** Look up lyrics in the background; resolves once they arrive, fail, or take too long. */
  private findLyrics(
    metadata: SongMetadata,
    mySession: number,
    embedded?: string,
  ): Promise<void> {
    const lookup = resolveSongLyrics(metadata, embedded)
      .then((resolved) => {
        if (mySession !== this.sessionSeq) return;
        this.activeMetadata = resolved.metadata;
        const effectiveLyrics = this.manualLyricsOverride ?? resolved.lyrics;
        if (!this.pendingPlainLyrics) {
          this.activeLyrics = effectiveLyrics;
        }
        this.callbacks.onMetadataAndLyrics(
          resolved.metadata,
          effectiveLyrics,
          resolved.lyricConfidence,
          resolved.lyricCandidates,
        );
        if (resolved.incomplete && !hasLyricText(effectiveLyrics)) {
          this.callbacks.onToast(
            "Couldn't reach the lyrics service. Reopen this song from Saved to try again.",
            'warning',
          );
        }
      })
      .catch(() => undefined)
      .then(() => {
        if (mySession !== this.sessionSeq) return;
        this.lyricsReady = true;
        this.reemitCurrentSnapshot();
      });
    const timeout = new Promise<void>((resolve) => {
      setTimeout(resolve, LYRICS_WAIT_LIMIT_MS);
    });
    return Promise.race([lookup, timeout]);
  }

  private async separateSong(song: AudioBuffer, isStale: () => boolean): Promise<void> {
    const windowSec =
      this.activeModelId === 'roformer-webgpu'
        ? ROFORMER_CHUNK_SEC
        : mdxChunkSec(this.device.mdxFrames);
    const spans = planSongChunks(
      song.length,
      Math.round(windowSec * song.sampleRate),
      Math.round(CHUNK_OVERLAP_SEC * song.sampleRate),
    );
    const stems = new StemBuilder(song, CHUNK_OVERLAP_SEC);
    this.stems = stems;
    const left = song.getChannelData(0);
    const right = song.getChannelData(1);
    this.separationStartedAtMs = performance.now();

    for (const [index, span] of spans.entries()) {
      if (isStale() || this.finishEarlyRequested) return;
      this.emitStatus(
        'separating',
        describeImportMessage({
          status: 'separating',
          separatedSec: this.separatedDurationSec,
          totalDurationSec: song.duration,
          provider: this.activeProvider,
        }),
      );
      const separated = await this.separator.separate({
        index,
        startSec: span.start / song.sampleRate,
        durationSec: (span.end - span.start) / song.sampleRate,
        sampleRate: song.sampleRate,
        left: left.subarray(span.start, span.end),
        right: right.subarray(span.start, span.end),
      });
      if (isStale()) return;
      stems.addChunk(separated, span.isLast);
      if (this.activeProvider === 'webgpu' && separated.provider === 'wasm') {
        this.activeProvider = 'wasm';
        this.callbacks.onToast('The GPU stopped responding, so the rest will be slower.', 'warning');
      }
      this.separatedDurationSec = separated.startSec + separated.durationSec;

      const melody = extractMelodyFromVocalStem(separated.vocalMono16k, 16000, separated.startSec, {
        includeRapBars: !this.isPreviewDsp,
        clarityMin: this.melodyClarityMin,
      });
      this.mergeIncrementalBars(melody.bars, separated.startSec);
    }
  }

  /** Sync lyrics to the finished vocal stem, save the song, and hand it to the stage. */
  private async finishSong(video: File | null, mySession: number): Promise<void> {
    const metadata = this.activeMetadata;
    if (!this.stems || !metadata || this.separatedDurationSec === 0) {
      throw new Error('No audio was found in that file.');
    }

    const buffers = this.stems.finish();
    this.stems = null;
    const { sampleRate, duration: durationSec } = buffers.vocals;
    const vocalLeft = buffers.vocals.getChannelData(0);
    const vocalRight = buffers.vocals.getChannelData(1);
    const stoppedEarly = this.songDurationSec - durationSec > 1;
    const finalMetadata: SongMetadata = {
      ...metadata,
      durationSec,
      ...(stoppedEarly ? { fullDurationSec: this.songDurationSec } : {}),
    };

    const vocalMono16k = downsampleStereoTo16kMono(vocalLeft, vocalRight, sampleRate);
    const synced = await this.syncLyrics(vocalMono16k, durationSec, mySession);
    if (mySession !== this.sessionSeq) return;

    let finalBars: readonly NoteBar[] = this.accumulatedBars;
    if (this.isPreviewDsp) {
      finalBars = extractMelodyFromVocalStem(vocalMono16k, 16000, 0, {
        includeRapBars: false,
        clarityMin: this.melodyClarityMin,
        ...(synced.lyrics?.isSynced && synced.lyrics.lines.length > 0
          ? { activeIntervals: synced.lyrics.lines }
          : {}),
      }).bars;
    }

    const modelId = this.activeModelId;
    const savedEntry = await this.cache
      .saveSong({
        metadata: finalMetadata,
        modelId,
        sampleRate,
        instrumentalLeft: buffers.instrumental.getChannelData(0),
        instrumentalRight: buffers.instrumental.getChannelData(1),
        vocalLeft,
        vocalRight,
        ...(synced.lyrics ? { lyrics: synced.lyrics } : {}),
        pitchBars: finalBars,
      })
      .catch(() => null);
    if (mySession !== this.sessionSeq) return;
    if (!savedEntry) {
      this.callbacks.onToast(
        "Couldn't save this song in your browser, so it will need preparing again next time.",
        'warning',
      );
    }

    this.emitStatus('idle', '');
    this.callbacks.onSongPrepared({
      metadata: finalMetadata,
      buffers,
      lyrics: synced.lyrics,
      bars: finalBars,
      modelId,
      savedEntry,
      autoSyncedPlainLyrics: synced.autoSyncedPlainLyrics,
    });

    if (savedEntry && video) {
      void this.cache
        .saveVideo(finalMetadata.id, modelId, video)
        .then(() => this.callbacks.onSavedSongsChanged());
    }
  }

  /**
   * Sync priority: explicit user LRC > pending user plain lyrics (auto-sync to vocals)
   * > unsynced LRCLIB plain fallback (auto-sync) > synced LRCLIB + vocal-activity drift check.
   */
  private async syncLyrics(
    vocalMono16k: Float32Array,
    durationSec: number,
    mySession: number,
  ): Promise<{ readonly lyrics: LyricsTrack | null; readonly autoSyncedPlainLyrics: boolean }> {
    const lyrics = this.manualLyricsOverride ?? this.activeLyrics;
    const plainSource =
      this.pendingPlainLyrics ?? (lyrics && !lyrics.isSynced ? lyrics.plainLyrics.trim() : '');

    if (plainSource) {
      this.pendingPlainLyrics = null;
      const synced =
        (this.aiPrecisionSyncEnabled
          ? await this.alignWithAi(plainSource, vocalMono16k, durationSec, mySession)
          : null) ?? autoSyncPlainLyricsToVocals(plainSource, vocalMono16k, 16000, durationSec);
      return { lyrics: synced, autoSyncedPlainLyrics: true };
    }

    if (
      !this.isPreviewDsp &&
      lyrics &&
      lyrics.isSynced &&
      lyrics.lines.length > 0 &&
      lyrics.source !== 'user-pasted'
    ) {
      const drift = detectLyricsDrift(vocalMono16k, lyrics.lines);
      const firstVocalOnsetSec = findFirstVocalOnsetSec(vocalMono16k);
      if (
        shouldApplyAutoDriftShift({
          drift,
          lines: lyrics.lines,
          audioDurationSec: durationSec,
          firstVocalOnsetSec,
        })
      ) {
        return {
          lyrics: applyOffsetToTrack(lyrics, Math.round(drift.estimatedOffsetMs)),
          autoSyncedPlainLyrics: false,
        };
      }
    }
    return { lyrics, autoSyncedPlainLyrics: false };
  }

  /** Word-by-word AI alignment with HUD progress. Returns `null` if it fails or is cancelled. */
  private async alignWithAi(
    plainText: string,
    vocalMono16k: Float32Array,
    durationSec: number,
    mySession: number,
  ): Promise<LyricsTrack | null> {
    const abort = new AbortController();
    this.step5AiSyncAbort = abort;
    const emitStep5 = (message: string, percent: number, indeterminate: boolean): void => {
      if (mySession !== this.sessionSeq || abort.signal.aborted) return;
      this.callbacks.onSnapshot({
        ...this.buildSnapshot('syncing', message),
        aiSyncProgress: { message, percent, indeterminate },
      });
    };
    emitStep5('Preparing lyric sync…', 8, true);
    try {
      return await alignLyricsTrackWithCtcModel({
        plainOrRawText: plainText,
        vocalMono16k,
        sampleRate: 16000,
        durationSec,
        signal: abort.signal,
        onProgress: (p: CtcAlignProgress) => {
          const ui = formatAiSyncStep(p);
          emitStep5(ui.message, ui.percent, ui.indeterminate);
        },
      });
    } catch {
      return null;
    } finally {
      if (this.step5AiSyncAbort === abort) {
        this.step5AiSyncAbort = null;
      }
    }
  }

  private resolveModelSelection(
    optionalOnnxModelUrl: string | undefined,
    advancedSeparation: boolean,
  ): {
    readonly requestedModelId: SeparationModelId;
    readonly modelUrl: string;
    readonly modelKey: string;
  } {
    const customUrl = optionalOnnxModelUrl?.trim();
    const requestedModelId: SeparationModelId = advancedSeparation
      ? 'roformer-webgpu'
      : 'mdx-voc-ft-webgpu';
    const modelUrl = customUrl || (advancedSeparation ? DEFAULT_ROFORMER_URL : DEFAULT_MDX_VOC_FT_URL);
    return {
      requestedModelId,
      modelUrl,
      modelKey: `${requestedModelId}|${modelUrl}`,
    };
  }

  private async ensureSeparatorInitialized(
    optionalOnnxModelUrl: string | undefined,
    reportToHud: boolean,
    mySession: number,
  ): Promise<SeparatorStatus> {
    const { requestedModelId, modelUrl, modelKey } = this.resolveModelSelection(
      optionalOnnxModelUrl,
      this.advancedSeparationEnabled,
    );

    if (this.initializedModelKey === modelKey && this.separator.getStatus().initialized) {
      const current = this.separator.getStatus();
      this.activeModelId = current.activeModelId;
      this.activeProvider = current.executionProvider;
      this.isPreviewDsp = current.isPreviewDsp;
      this.modelReady = true;
      this.callbacks.onBackgroundModelStatus?.({
        progress: null,
        ready: true,
        provider: current.executionProvider,
        isPreviewDsp: current.isPreviewDsp,
        modelId: current.activeModelId,
      });
      return current;
    }

    if (this.inFlightModelPromise && this.inFlightModelKey === modelKey) {
      if (reportToHud && this.lastModelProgress && mySession === this.sessionSeq) {
        this.emitStatus('loading-model', this.lastModelProgress.message, {
          modelProgress: this.lastModelProgress,
        });
      }
      return this.inFlightModelPromise;
    }

    const webgpu = await isWebGpuAvailable();
    this.activeModelId = requestedModelId;
    this.isPreviewDsp = false;
    this.modelReady = false;

    const modelLabel = requestedModelId === 'roformer-webgpu' ? 'RoFormer' : 'AI';
    const initialProgress: ModelLoadProgress = {
      phase: 'downloading',
      loadedBytes: 0,
      executionProvider: webgpu ? 'webgpu' : 'wasm',
      message: `Downloading ${modelLabel} vocal-removal model…`,
    };

    this.lastModelProgress = initialProgress;
    this.callbacks.onBackgroundModelStatus?.({
      progress: initialProgress,
      ready: false,
      provider: initialProgress.executionProvider ?? (webgpu ? 'webgpu' : 'wasm'),
      isPreviewDsp: false,
      modelId: requestedModelId,
    });

    if (reportToHud && mySession === this.sessionSeq) {
      this.emitStatus('loading-model', initialProgress.message, {
        modelProgress: initialProgress,
      });
    }

    const promise = this.separator
      .init({
        modelId: requestedModelId,
        modelUrl,
        preferWebGpu: webgpu,
        mdxFrames: this.device.mdxFrames,
        gpuEngine: this.device.gpuEngine,
        onProgress: (progress) => {
          this.lastModelProgress = progress;
          this.callbacks.onBackgroundModelStatus?.({
            progress,
            ready: progress.phase === 'ready',
            provider: progress.executionProvider ?? this.activeProvider,
            isPreviewDsp: progress.executionProvider === 'dsp',
            modelId: requestedModelId,
          });
          if (this.lastEmittedStatus === 'loading-model') {
            this.emitStatus('loading-model', progress.message, { modelProgress: progress });
          }
        },
      })
      .then((sepStatus) => {
        this.initializedModelKey = modelKey;
        this.activeModelId = sepStatus.activeModelId;
        this.activeProvider = sepStatus.executionProvider;
        this.isPreviewDsp = sepStatus.isPreviewDsp;
        this.modelReady = true;
        this.callbacks.onBackgroundModelStatus?.({
          progress: null,
          ready: true,
          provider: sepStatus.executionProvider,
          isPreviewDsp: sepStatus.isPreviewDsp,
          modelId: sepStatus.activeModelId,
        });
        if (sepStatus.isPreviewDsp && reportToHud) {
          this.callbacks.onToast(
            `${modelLabel} unavailable (offline or blocked) — using Fast Mode vocal removal instead.`,
            'warning',
          );
        }
        if (this.lastEmittedStatus !== 'idle') {
          this.reemitCurrentSnapshot();
        }
        return sepStatus;
      })
      .catch(async () => {
        // Hard fallback to Fast Mode if worker/runtime initialization threw unexpectedly
        const fallbackStatus = await this.separator.init({
          modelId: 'dsp-midside',
          preferWebGpu: false,
        });
        this.initializedModelKey = null;
        this.activeModelId = fallbackStatus.activeModelId;
        this.activeProvider = fallbackStatus.executionProvider;
        this.isPreviewDsp = true;
        this.modelReady = true;
        this.callbacks.onBackgroundModelStatus?.({
          progress: null,
          ready: true,
          provider: 'dsp',
          isPreviewDsp: true,
          modelId: 'dsp-midside',
        });
        if (reportToHud) {
          this.callbacks.onToast(
            `${modelLabel} unavailable — fell back to Fast Mode vocal removal.`,
            'warning',
          );
        }
        if (this.lastEmittedStatus !== 'idle') {
          this.reemitCurrentSnapshot();
        }
        return fallbackStatus;
      })
      .finally(() => {
        if (this.inFlightModelKey === modelKey) {
          this.inFlightModelKey = null;
          this.inFlightModelPromise = null;
        }
      });

    this.inFlightModelKey = modelKey;
    this.inFlightModelPromise = promise;
    return promise;
  }

  private mergeIncrementalBars(newBars: readonly NoteBar[], chunkStartSec: number): void {
    const cutoff = chunkStartSec > 0 ? chunkStartSec + CHUNK_OVERLAP_SEC * 0.5 : 0;
    const kept = this.accumulatedBars.filter((b) => b.endSec <= cutoff + 0.05);
    const additions = newBars.filter((b) => b.startSec >= cutoff);
    this.accumulatedBars = [...kept, ...additions]
      .sort((a, b) => a.startSec - b.startSec)
      .map((bar, id) => ({ ...bar, id }));
    this.callbacks.onNoteBarsUpdated(this.accumulatedBars);
  }

  private reemitCurrentSnapshot(): void {
    if (this.lastEmittedStatus === 'idle') return;
    this.emitStatus(this.lastEmittedStatus, this.lastEmittedMessage, {
      ...(this.lastModelProgress && this.lastEmittedStatus === 'loading-model'
        ? { modelProgress: this.lastModelProgress }
        : {}),
      ...(this.lastEmittedStatus === 'error' ? { errorMessage: this.lastEmittedMessage } : {}),
    });
  }

  private estimateRemainingSec(): number {
    const elapsedSec = (performance.now() - this.separationStartedAtMs) / 1000;
    const leftSec = Math.max(0, this.songDurationSec - this.separatedDurationSec);
    return (elapsedSec / this.separatedDurationSec) * leftSec;
  }

  private emitStatus(
    status: ImportStatus,
    message: string,
    details?: { readonly errorMessage?: string; readonly modelProgress?: ModelLoadProgress },
  ): void {
    this.lastEmittedStatus = status;
    this.lastEmittedMessage = message;
    this.callbacks.onSnapshot({ ...this.buildSnapshot(status, message), ...details });
  }

  private buildSnapshot(status: ImportStatus, message: string): ImportSnapshot {
    const active = status !== 'idle';
    return {
      active,
      status,
      message,
      separatedSec: this.separatedDurationSec,
      modelId: this.activeModelId,
      isPreviewDsp: this.isPreviewDsp,
      stageStep: resolveImportStageStep(status),
      ...(active
        ? {
            modelReady: this.modelReady,
            lyricsReady: this.lyricsReady,
            fileReady: this.songDurationSec > 0,
          }
        : {}),
      ...(active && this.songDurationSec > 0 ? { totalDurationSec: this.songDurationSec } : {}),
      ...(status === 'separating' ? { provider: this.activeProvider } : {}),
      ...(status === 'separating' && this.separatedDurationSec > 0
        ? { remainingSec: this.estimateRemainingSec() }
        : {}),
    };
  }
}

/**
 * Length of audio to separate per step: a whole number of overlapping model windows closest to
 * 10 s, so no model run is spent on audio that is already covered.
 */
function mdxChunkSec(frames: number): number {
  const windowSamples = mdxWindowSamples(frames);
  const step = Math.floor((1 - MDX_DEFAULT_OVERLAP) * windowSamples);
  const target = MDX_TARGET_CHUNK_SEC * MDX_SAMPLE_RATE + 2 * MDX_TRIM;
  const extraWindows = Math.max(1, Math.round((target - windowSamples) / step));
  return (windowSamples + extraWindows * step - 2 * MDX_TRIM) / MDX_SAMPLE_RATE;
}

function assertSupportedDuration(durationSec: number | undefined): void {
  if (durationSec !== undefined && durationSec > MAX_SONG_DURATION_SEC) {
    throw new Error(
      `That file is ${formatTime(durationSec)} long. MikroFun can prepare songs up to ${formatTime(MAX_SONG_DURATION_SEC)}.`,
    );
  }
}

function formatAiSyncStep(p: CtcAlignProgress): {
  readonly message: string;
  readonly percent: number;
  readonly indeterminate: boolean;
} {
  const pct = Math.max(0, Math.min(100, Math.round(p.percent ?? 0)));
  if (p.phase === 'downloading') {
    if (p.totalBytes && p.totalBytes > 0) {
      const loadedMb = ((p.loadedBytes ?? 0) / 1048576).toFixed(0);
      const totalMb = (p.totalBytes / 1048576).toFixed(0);
      return {
        message: `Downloading lyric sync model (${loadedMb} / ${totalMb} MB · ${pct}%)…`,
        percent: Math.max(4, pct),
        indeterminate: false,
      };
    }
    return {
      message: 'Downloading lyric sync model…',
      percent: 15,
      indeterminate: true,
    };
  }
  if (p.phase === 'compiling') {
    return {
      message: 'Preparing lyric sync model…',
      percent: 100,
      indeterminate: true,
    };
  }
  return {
    message: `Aligning lyrics to vocals (${pct}%)…`,
    percent: Math.max(6, pct),
    indeterminate: false,
  };
}
