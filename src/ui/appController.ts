/**
 * Top-level MikroFun (`Editorial Hug`) Karaoke Stage application controller.
 *
 * Coordinates playback (`KaraokePlaybackEngine`), the video backdrop (`VideoBackdrop`),
 * full-width bottom Melody Ribbon (`PitchStageCanvas`), Apple Music Sing scrolling lyrics
 * (`LyricsOverlayController`), live scoring (`KaraokeScoringEngine`), mic / simulated singing,
 * OPFS cache, background model preloading, top-right Settings popover (including Advanced
 * Audio Separation), and song uploads (`SongImportController`).
 */

import {
  KaraokePlaybackEngine,
  LocalVideoBackdrop,
  SongOpfsCache,
  YouTubeBackgroundPlayer,
  detectDevice,
  downsampleStereoTo16kMono,
  type PlaybackMonitorMode,
  type TrackAudioBuffers,
  type VideoBackdrop,
} from '../audio';
import {
  LYRIC_DURATION_MISMATCH_THRESHOLD_SEC,
  alignLyricsTrackWithCtcModel,
  applyOffsetToTrack,
  autoSyncPlainLyricsToVocals,
  checkLyricsDurationMatch,
  containsJapaneseScript,
  containsKanji,
  enrichLyricsTrackWithJapaneseRomaji,
  isCtcModelCached,
  isSameSong,
  lookupLyrics,
  rerankCandidatesForVideoDuration,
  syncTrackToVocals,
  VOCAL_SYNC_VERSION,
  type CtcAlignProgress,
} from '../lyrics';
import {
  DEFAULT_OFFLINE_CLARITY_MIN,
  KaraokeScoringEngine,
  extractMelodyFromVocalStem,
  filterBarsToLyricWindows,
} from '../pitch';
import type {
  LyricMatchCandidate,
  LyricMatchConfidence,
  LyricsTrack,
  MicPitchSample,
  NoteBar,
  SeparationModelId,
  SongMetadata,
  VideoPlaybackStatus,
} from '../types/karaoke';
import {
  SongImportController,
  createIdleImportSnapshot,
  type ImportSnapshot,
  type PreparedSong,
} from './importFlow';
import { formatTime } from './formatters';
import { LyricsOverlayController } from './lyricsOverlay';
import { MicSessionController } from './micControls';
import { StageModalsController } from './modals';
import { PitchStageCanvas } from './pitchCanvas';
import { SimulatedSinger } from './simulatedSinger';
import { bindStageControls } from './stageBindings';
import { buildStageScrimBackground } from './stageTemplate';
import {
  mountStageView,
  setLyricsConfirmPromptVisible,
  setMicReadyPromptVisible,
  setSignedSecText,
  setTogglePillState,
  showStageToast,
  updateImportHud,
  updateLiveStatusPill,
  updatePitchCueBadge,
  updatePlayPauseButton,
  updateScoreHud,
  updateTrackLyricsPill,
  type StageDomRefs,
} from './stageView';
import {
  deriveLiveStatusPill,
  derivePitchCue,
  type BackgroundModelStatus,
} from './statusFormatter';
import { TutorialTourController, isTutorialSeen } from './tutorialTour';
import { hasLyricText } from './songLookup';
import { ScreenWakeLock } from './wakeLock';

const VIDEO_SYNC_INTERVAL_MS = 250;
const YT_AMBIENT_FALLBACK_TIMEOUT_MS = 5000;
const MELODY_CLARITY_STORAGE_KEY = 'mikrofun:melody-clarity-min';
const AI_PRECISION_SYNC_STORAGE_KEY = 'mikrofun:aiPrecisionSync:v1';
const LYRIC_OFFSET_STORAGE_PREFIX = 'mikrofun:lyricOffset:v1:';
const LYRIC_OFFSET_LIMIT_MS = 15000;

const EMPTY_STAGE_TITLE = 'Ready to Sing';
const EMPTY_STAGE_HINT = 'Upload a song above or open Saved';
const FILE_PICKER_HINT = 'Choose a song or music video, or drop it here…';

const TUTORIAL_PREVIEW_IMPORT_SNAPSHOT: ImportSnapshot = {
  active: true,
  status: 'separating',
  modelReady: true,
  lyricsReady: true,
  fileReady: true,
  message: 'Removing vocals · 1:32 / 4:18',
  separatedSec: 92,
  totalDurationSec: 258,
  modelId: 'mdx-voc-ft-webgpu',
  isPreviewDsp: false,
};

/** Main lifecycle controller binding the MikroFun Stage UI to all feature engines. */
export class KaraokeAppController {
  private readonly refs: StageDomRefs;
  private readonly playback = new KaraokePlaybackEngine();
  private readonly cache = new SongOpfsCache();
  private readonly scoring = new KaraokeScoringEngine();
  private readonly simSinger = new SimulatedSinger();
  private readonly pitchCanvas: PitchStageCanvas;
  private readonly lyricsOverlay: LyricsOverlayController;
  private readonly micSession: MicSessionController;
  private readonly modals: StageModalsController;
  private readonly songImport: SongImportController;
  private readonly tutorialTour: TutorialTourController;
  private readonly wakeLock = new ScreenWakeLock();
  private readonly isIos = detectDevice().isIos;

  private octaveInvariant = true;
  private showMelody = true;
  private showScore = true;
  private videoBackgroundVisible = true;
  private advancedSeparation = false;
  private aiPrecisionSyncEnabled = !detectDevice().isIos && loadSavedAiPrecisionSync();
  private aiSyncModelCached = false;
  private melodyClarityMin = loadSavedMelodyClarity();
  private settingsOpen = false;
  private lyricUserOffsetMs = 0;
  private isScrubbing = false;

  private readonly handleDocumentClick = (event: MouseEvent): void => {
    if (!this.settingsOpen) return;
    const target = event.target;
    if (!(target instanceof Node)) return;
    if (this.refs.settingsMenu.contains(target) || this.refs.settingsBtn.contains(target)) {
      return;
    }
    this.setSettingsOpen(false);
  };

  /** Phones cut the sound while the page is in the background; bring it back on return. */
  private readonly handleVisibilityChange = (): void => {
    if (document.visibilityState === 'visible' && this.playback.getIsPlaying()) {
      void this.playback.wake();
    }
  };

  private readonly handleDocumentKeyDown = (event: KeyboardEvent): void => {
    if (this.settingsOpen && event.key === 'Escape') {
      this.setSettingsOpen(false);
      this.refs.settingsBtn.focus();
    }
  };

  private activeVocalEntrySec = 0;
  private activeDurationSec = 0;
  private activeLyricsPlain = '';
  private activeLyricsTrack: LyricsTrack | null = null;
  private activeLyricCandidates: readonly LyricMatchCandidate[] = [];
  private activeLyricConfidence: LyricMatchConfidence = 'none';
  private activeLyricDurationSec: number | undefined = undefined;
  private activeLyricDurationMismatchReason: string | null = null;
  private knownSongDurationSec = 0;
  private lyricsConfirmedByUser = false;
  private activeThumbnailUrl: string | undefined = undefined;
  private activeTrackIsFastMode = false;
  private activeSongMetadata: SongMetadata | null = null;
  private activeTrackBuffers: TrackAudioBuffers | null = null;
  private activeModelId: SeparationModelId = 'mdx-voc-ft-webgpu';
  private rawNoteBars: readonly NoteBar[] = [];
  private activeNoteBars: readonly NoteBar[] = [];
  private romajiEnrichmentSeq = 0;
  private aiSyncAbort: AbortController | null = null;
  private aiSyncStatusText: string | null = null;
  private aiSyncSeq = 0;
  private activeVocalMono16k: { readonly samples: Float32Array; readonly sampleRate: number } | null = null;
  private pendingPlainLyrics: string | null = null;
  private autoResumeMicOnPlay = false;
  private backdrop: VideoBackdrop | null = null;
  private backdropSeq = 0;
  private rafId = 0;
  private lastVideoSyncMs = 0;

  // Live Status Pill & Pitch Cue state
  private importSnapshot: ImportSnapshot = createIdleImportSnapshot();
  private tutorialPreviewingImportHud = false;
  private backgroundModelStatus: BackgroundModelStatus | null = null;
  private videoStatus: VideoPlaybackStatus = 'idle';
  private isLoadingTrack = false;
  private hasStartedPlayback = false;
  private hasLoadedTrack = false;
  private hasLoadedLyrics = false;
  private wasPlayingLastFrame = false;
  private lastRenderedPillKey = '';
  private lastRenderedCueKey = '';

  public constructor(root: HTMLElement) {
    this.refs = mountStageView(root);
    this.pitchCanvas = new PitchStageCanvas(this.refs.pitchCanvas);
    this.lyricsOverlay = new LyricsOverlayController(this.refs.lyricsMount, {
      onSeekToTime: (sec) => this.seekTo(sec),
      onProvideLyrics: () => this.openLyricsPickerModal(),
      onOpenSavedSongs: () => {
        this.setSettingsOpen(false);
        void this.refreshCacheUi(true);
      },
    });
    this.micSession = new MicSessionController(
      this.refs,
      () => this.playback.getCurrentTime(),
      (sample) => this.handleSingerSample(sample),
    );

    this.modals = new StageModalsController(root, {
      getDurationSec: () => this.activeDurationSec || this.playback.getDuration(),
      onApplyLyrics: (track) => this.applyManualLyrics(track),
      onSelectCandidate: (candidate) => this.applySelectedCandidate(candidate),
      onSearchLyrics: (title, artist) => this.searchLyrics(title, artist),
      onPlayCachedSong: (key) => {
        this.refs.songFileNameEl.textContent = FILE_PICKER_HINT;
        void this.songImport.loadFromCache(key);
      },
      onDeleteCachedSong: async (key) => {
        await this.cache.deleteSong(key);
        await this.refreshCacheUi(true);
      },
    });

    this.songImport = new SongImportController(this.cache, {
      onSnapshot: (snap) => {
        this.importSnapshot = snap;
        this.wakeLock.setWanted(snap.active && snap.status !== 'error');
        if (snap.active && this.tutorialPreviewingImportHud) {
          this.tutorialPreviewingImportHud = false;
          this.refs.importHud.classList.remove('pointer-events-none');
        }
        if (!this.tutorialPreviewingImportHud) {
          updateImportHud(this.refs, snap);
        }
        this.lyricsOverlay.setImportLoadingState(describeStageLoadingMessage(snap));
        this.refreshLiveStatusPill();
      },
      onBackgroundModelStatus: (status) => {
        this.backgroundModelStatus = status;
        this.refreshLiveStatusPill();
      },
      onFileRead: (metadata, video) => {
        this.activeSongMetadata = metadata;
        this.knownSongDurationSec = metadata.durationSec;
        this.showTrackDetails(metadata);
        this.lyricsOverlay.setHasActiveSong(true);
        if (video) this.mountLocalVideo(video);
        else this.unmountBackdrop();
      },
      onMetadataAndLyrics: (meta, lyrics, confidence, candidates) =>
        this.applyMetadataAndLyrics(meta, lyrics, confidence, candidates),
      onCachedSongLoaded: (meta, buffers, lyrics, bars, modelId, video) => {
        this.cancelAiPrecisionSync(false);
        this.pendingPlainLyrics = null;
        const hasSavedLyrics = Boolean(
          lyrics && (lyrics.lines.length > 0 || lyrics.plainLyrics.trim().length > 0),
        );
        this.activeLyricCandidates = [];
        this.activeLyricConfidence = hasSavedLyrics ? 'high' : 'none';
        this.activeLyricDurationSec = undefined;
        this.activeLyricDurationMismatchReason = null;
        this.knownSongDurationSec = songLengthSec(meta);
        this.lyricsConfirmedByUser = hasSavedLyrics;
        setLyricsConfirmPromptVisible(this.refs, false);
        this.mountLoadedBuffers(
          meta,
          buffers,
          lyrics,
          bars,
          modelId === 'roformer-webgpu' ? 'Saved · Advanced' : 'Saved',
          modelId,
        );
        this.mountSavedBackdrop(meta, video);
      },
      onSongPrepared: (song) => this.startPreparedSong(song),
      onSavedSongsChanged: () => void this.refreshCacheUi(false),
      onNoteBarsUpdated: (bars) => this.setNoteBars(bars, false),
      onToast: (msg, tone) => showStageToast(this.refs.toastContainer, msg, tone),
    });

    this.tutorialTour = new TutorialTourController(root, {
      onStepChange: (step) => {
        if (step?.id === 'take-your-time' && !this.importSnapshot.active) {
          this.tutorialPreviewingImportHud = true;
          this.refs.importHud.classList.add('pointer-events-none');
          updateImportHud(this.refs, TUTORIAL_PREVIEW_IMPORT_SNAPSHOT);
          return;
        }
        if (this.tutorialPreviewingImportHud) {
          this.tutorialPreviewingImportHud = false;
          this.refs.importHud.classList.remove('pointer-events-none');
          updateImportHud(this.refs, this.importSnapshot);
        }
      },
      onFinish: () => {
        this.refs.songFileInput.focus();
      },
    });

    this.wireControls();
    document.addEventListener('click', this.handleDocumentClick);
    document.addEventListener('keydown', this.handleDocumentKeyDown);
    document.addEventListener('visibilitychange', this.handleVisibilityChange);
    this.refreshLiveStatusPill();
    this.startRenderLoop();
    void this.bootstrap();
  }

  public async destroy(): Promise<void> {
    cancelAnimationFrame(this.rafId);
    document.removeEventListener('click', this.handleDocumentClick);
    document.removeEventListener('keydown', this.handleDocumentKeyDown);
    document.removeEventListener('visibilitychange', this.handleVisibilityChange);
    this.cancelAiPrecisionSync(false);
    this.tutorialTour.destroy();
    this.micSession.stop();
    this.unmountBackdrop();
    this.pitchCanvas.destroy();
    await this.songImport.dispose();
    await this.playback.destroy();
  }

  private async bootstrap(): Promise<void> {
    this.refs.advancedModelUrlInput.value = this.modals.getOnnxModelUrl();
    this.refs.melodyClaritySlider.value = this.melodyClarityMin.toFixed(2);
    this.refs.melodyClarityValueEl.textContent = this.melodyClarityMin.toFixed(2);
    this.songImport.setMelodyClarityMin(this.melodyClarityMin);
    this.songImport.setAiPrecisionSyncEnabled(this.aiPrecisionSyncEnabled);
    this.syncAiPrecisionSettingsUi();
    if (this.isIos) {
      this.disableHeavyModelSettings();
    }
    void isCtcModelCached()
      .then((cached) => {
        this.aiSyncModelCached = cached;
        this.syncAiPrecisionSettingsUi();
      })
      .catch(() => undefined);
    if (!isTutorialSeen()) {
      requestAnimationFrame(() => this.tutorialTour.start(0));
    }
    // Non-blocking background MDX AI model warmup (cached once in browser Cache API)
    void this.songImport.preloadModel(this.resolveActiveModelUrl(), this.advancedSeparation);
    await this.refreshCacheUi(false);
  }

  /** Return the loaded song's 16 kHz mono vocal stem, or `null` until a song has been prepared. */
  /** Retime lyrics to the loaded song's vocals; the quick preview separation is too rough for it. */
  private fitToActiveVocals(track: LyricsTrack): LyricsTrack {
    const vocal = this.activeVocalMono16k;
    return vocal && !this.activeTrackIsFastMode ? syncTrackToVocals(track, vocal.samples) : track;
  }

  public getActiveVocalMono16k(): { readonly samples: Float32Array; readonly sampleRate: number } | null {
    return this.activeVocalMono16k;
  }

  private resolveActiveModelUrl(): string | undefined {
    if (!this.advancedSeparation) {
      return undefined;
    }
    const advancedUrl = this.refs.advancedModelUrlInput.value.trim();
    return advancedUrl || this.modals.getOnnxModelUrl() || undefined;
  }

  private startPreparedSong(song: PreparedSong): void {
    if (song.autoSyncedPlainLyrics) {
      this.pendingPlainLyrics = null;
    }

    // Mount the separated stems + synced lyrics paused cleanly at 0:00 (never auto-play!)
    this.mountLoadedBuffers(
      song.metadata,
      song.buffers,
      song.lyrics,
      song.bars,
      song.modelId === 'roformer-webgpu' ? 'Saved · Advanced' : 'Saved',
      song.modelId,
    );
    this.backdrop?.syncToMasterClock(0);
    this.lyricsOverlay.update(0);

    if (song.savedEntry) {
      void this.refreshCacheUi(false);
    }

    if (song.autoSyncedPlainLyrics) {
      showStageToast(
        this.refs.toastContainer,
        'Auto-synced pasted lyrics to the vocals. Song ready — press Play whenever you\'re ready to sing!',
        'success',
      );
      return;
    }

    showStageToast(
      this.refs.toastContainer,
      'Song ready — press Play whenever you\'re ready to sing!',
      'success',
    );
  }

  private mountLoadedBuffers(
    metadata: SongMetadata,
    buffers: TrackAudioBuffers,
    lyrics: LyricsTrack | null,
    bars: readonly NoteBar[],
    sourceLabel: string,
    modelId: SeparationModelId,
  ): void {
    const duration = this.playback.loadFromBuffers(buffers);
    this.activeDurationSec = duration;
    this.activeSongMetadata = { ...metadata, durationSec: duration };
    this.activeTrackBuffers = buffers;
    this.activeModelId = modelId;
    this.hasStartedPlayback = false;
    this.hasLoadedTrack = true;
    this.wasPlayingLastFrame = false;
    this.isLoadingTrack = false;
    this.lyricsOverlay.setHasActiveSong(true);
    this.refs.scrubSlider.max = duration.toFixed(2);
    this.refs.scrubSlider.value = '0';
    this.refs.currentTimeEl.textContent = '0:00';
    this.refs.durationEl.textContent = formatTime(duration);
    updatePlayPauseButton(this.refs, 'ready');

    // Cache 16 kHz mono vocal stem for instant plain-lyrics auto-sync
    const left = buffers.vocals.getChannelData(0);
    const right = buffers.vocals.numberOfChannels > 1 ? buffers.vocals.getChannelData(1) : left;
    this.activeVocalMono16k = {
      samples: downsampleStereoTo16kMono(left, right, buffers.vocals.sampleRate),
      sampleRate: 16000,
    };

    this.showTrackDetails(metadata);
    this.refs.trackSourceBadge.textContent = sourceLabel;
    this.refs.trackSourceBadge.classList.remove('hidden');
    this.activeTrackIsFastMode = modelId === 'dsp-midside';

    // Gently prompt user to enable mic once a song is ready (never fire surprise getUserMedia!)
    setMicReadyPromptVisible(this.refs, !this.micSession.isActive() && !this.simSinger.isEnabled());

    let effectiveLyrics = lyrics;
    let lyricsUpdated = false;
    if (this.pendingPlainLyrics && (!effectiveLyrics || !effectiveLyrics.isSynced)) {
      effectiveLyrics = autoSyncPlainLyricsToVocals(
        this.pendingPlainLyrics,
        this.activeVocalMono16k.samples,
        this.activeVocalMono16k.sampleRate,
        duration,
      );
      lyricsUpdated = true;
      this.pendingPlainLyrics = null;
      this.songImport.setPendingPlainLyrics(null);
      showStageToast(
        this.refs.toastContainer,
        'Auto-synced pasted lyrics to the vocals. Fine-tune anytime in Settings → Lyric Timing.',
        'success',
      );
    }

    if (effectiveLyrics) {
      const repaired = repairOvershiftedLyricsTrack(effectiveLyrics, duration);
      if (repaired !== effectiveLyrics) {
        effectiveLyrics = repaired;
        lyricsUpdated = true;
      }
      // Songs saved before timing was fitted to the vocals get it now, once.
      if (needsVocalSync(effectiveLyrics)) {
        effectiveLyrics = this.fitToActiveVocals(effectiveLyrics);
        lyricsUpdated = true;
        if (effectiveLyrics.vocalSync?.matched) saveSongLyricOffsetMs(metadata.id, 0);
      }
    }

    if (effectiveLyrics) {
      this.applyLyricsTrack(effectiveLyrics, trackShouldAutoRomanize(effectiveLyrics, metadata.language));
    } else {
      this.romajiEnrichmentSeq += 1;
      this.activeLyricsTrack = null;
      this.lyricsOverlay.setTrack(null, 0);
      this.updateLyricsPresenceUi(false);
    }

    let rawBars = bars;
    if (
      this.activeTrackIsFastMode &&
      effectiveLyrics?.isSynced &&
      effectiveLyrics.lines.length > 0 &&
      (lyricsUpdated || bars.length === 0)
    ) {
      rawBars = extractMelodyFromVocalStem(this.activeVocalMono16k.samples, 16000, 0, {
        includeRapBars: false,
        clarityMin: this.melodyClarityMin,
      }).bars;
    }

    this.scoring.reset();
    this.simSinger.resetClock();
    this.setNoteBars(rawBars, true);
    updateScoreHud(this.refs, this.scoring.getState());
    this.applyPitchCue(null);

    if (lyricsUpdated && effectiveLyrics) {
      void this.persistActiveTrackLyrics(effectiveLyrics);
    }

    if (duration > 0) {
      this.evaluateActiveLyricsForSongDuration(songLengthSec(this.activeSongMetadata));
    }
    this.refreshLiveStatusPill();
  }

  private showTrackDetails(metadata: SongMetadata): void {
    this.refs.trackTitleEl.textContent = metadata.title;
    this.refs.trackArtistEl.textContent = metadata.artist;
    this.setAmbientThumbnail(metadata.thumbnailUrl);
  }

  private openLyricsPickerModal(): void {
    this.setSettingsOpen(false);
    const meta = this.activeSongMetadata;
    this.modals.openLyricsModal(
      this.activeLyricsPlain,
      this.activeLyricCandidates,
      this.activeLyricsTrack?.lrclibId,
      meta,
    );

    if (this.activeLyricCandidates.length === 0 && meta) {
      const targetSongId = meta.id;
      const knownDur = songLengthSec(meta);
      void lookupLyrics({
        title: meta.title,
        artist: meta.artist,
        ...(meta.rawTitle ? { youtubeTitle: meta.rawTitle } : {}),
        ...(meta.channelName ? { youtubeChannel: meta.channelName } : {}),
        ...(meta.youtubeVideoId ? { youtubeVideoId: meta.youtubeVideoId } : {}),
        ...(knownDur > 0 ? { durationSec: knownDur } : {}),
      })
        .then((res) => {
          if (this.activeSongMetadata?.id !== targetSongId || res.candidates.length === 0) {
            return;
          }
          this.activeLyricCandidates = res.candidates;
          if (this.modals.isLyricsModalOpen()) {
            this.modals.showLyricsCandidates(
              this.activeLyricCandidates,
              this.activeLyricsTrack?.lrclibId,
            );
          }
        })
        .catch(() => {
          // Non-fatal: manual paste remains immediately available.
        });
    }
  }

  /** Search lyrics by a title/artist the user typed (file names and tags are often unhelpful). */
  private async searchLyrics(title: string, artist: string): Promise<readonly LyricMatchCandidate[]> {
    const songId = this.activeSongMetadata?.id;
    const { candidates } = await lookupLyrics({
      title,
      artist,
      ...(this.knownSongDurationSec > 0 ? { durationSec: this.knownSongDurationSec } : {}),
    });
    if (candidates.length > 0 && this.activeSongMetadata?.id === songId) {
      this.activeLyricCandidates = candidates;
    }
    return candidates;
  }

  private applyMetadataAndLyrics(
    metadata: SongMetadata,
    lyrics: LyricsTrack,
    confidence: LyricMatchConfidence = 'high',
    candidates: readonly LyricMatchCandidate[] = [],
  ): void {
    this.activeVocalEntrySec = 0;
    this.activeLyricCandidates = candidates;
    this.activeLyricConfidence = confidence;
    this.activeLyricDurationSec = resolveCandidateDurationForTrack(lyrics, candidates);
    this.activeLyricDurationMismatchReason = null;
    this.lyricsOverlay.setHasActiveSong(true);
    this.refs.jumpVocalsBtn.classList.add('hidden');
    this.refs.vocalEntryMarker.classList.add('hidden');
    this.showTrackDetails(metadata);
    if (!this.pendingPlainLyrics) {
      const vocal = this.activeVocalMono16k;
      // A saved song that had no lyrics is already loaded: time plain ones now, and keep the result.
      const isLateFind = vocal !== null && hasLyricText(lyrics);
      const track =
        isLateFind && !lyrics.isSynced
          ? autoSyncPlainLyricsToVocals(
              lyrics.plainLyrics,
              vocal.samples,
              vocal.sampleRate,
              this.activeDurationSec,
            )
          : this.fitToActiveVocals(lyrics);
      if (isLateFind) saveSongLyricOffsetMs(this.activeSongMetadata?.id, 0);
      this.applyLyricsTrack(track, trackShouldAutoRomanize(track, metadata.language));
      if (isLateFind) {
        this.lyricsConfirmedByUser = confidence === 'high';
        this.refreshFastModeBarsForLyrics(track);
        void this.persistActiveTrackLyrics(track);
      }
    }
    this.evaluateActiveLyricsForSongDuration(songLengthSec(metadata));
  }

  private applyLyricsTrack(track: LyricsTrack, autoRomanize: boolean): void {
    const savedOffset = loadSavedSongLyricOffsetMs(this.activeSongMetadata?.id);
    this.lyricUserOffsetMs = savedOffset;
    this.syncLyricOffsetUi();
    this.activeLyricsTrack = track;
    this.activeLyricsPlain = track.plainLyrics;
    this.lyricsOverlay.setShowRomanization(autoRomanize);
    setTogglePillState(this.refs.romanizationBtn, autoRomanize, 'sky');
    this.lyricsOverlay.setTrack(track, savedOffset);
    this.updateLyricsPresenceUi(track.lines.length > 0 || track.plainLyrics.trim().length > 0);
    this.applyEffectiveNoteBars(false);
    this.maybeEnrichJapaneseRomaji(track);
  }

  private applySelectedCandidate(candidate: LyricMatchCandidate): void {
    this.lyricsConfirmedByUser = true;
    this.activeLyricConfidence = 'high';
    this.activeLyricDurationSec = candidate.durationSec;
    this.activeLyricDurationMismatchReason = null;
    setLyricsConfirmPromptVisible(this.refs, false);
    this.lyricUserOffsetMs = 0;
    saveSongLyricOffsetMs(this.activeSongMetadata?.id, 0);
    this.syncLyricOffsetUi();

    let chosenTrack: LyricsTrack = { ...candidate.track, confirmedByUser: true };
    if (!chosenTrack.isSynced && chosenTrack.plainLyrics.trim()) {
      const vocal = this.getActiveVocalMono16k();
      if (vocal && vocal.samples.length > 0) {
        const durationSec =
          this.activeDurationSec > 0 ? this.activeDurationSec : vocal.samples.length / vocal.sampleRate;
        const autoSynced = autoSyncPlainLyricsToVocals(
          chosenTrack.plainLyrics,
          vocal.samples,
          vocal.sampleRate,
          durationSec,
        );
        chosenTrack = { ...autoSynced, lrclibId: candidate.id, confirmedByUser: true };
      } else {
        this.pendingPlainLyrics = chosenTrack.plainLyrics.trim();
        this.songImport.setPendingPlainLyrics(this.pendingPlainLyrics);
      }
    } else {
      chosenTrack = this.fitToActiveVocals(chosenTrack);
      this.pendingPlainLyrics = null;
      this.songImport.setPendingPlainLyrics(null);
      this.songImport.setManualLyricsOverride(chosenTrack);
    }

    const shouldRomanize = trackShouldAutoRomanize(chosenTrack, this.activeSongMetadata?.language);
    if (shouldRomanize) {
      this.lyricsOverlay.setShowRomanization(true);
      setTogglePillState(this.refs.romanizationBtn, true, 'sky');
    }

    this.activeLyricsTrack = chosenTrack;
    this.activeLyricsPlain = chosenTrack.plainLyrics;
    this.lyricsOverlay.setTrack(chosenTrack, 0);
    this.updateLyricsPresenceUi(chosenTrack.lines.length > 0 || chosenTrack.plainLyrics.trim().length > 0);
    this.refreshFastModeBarsForLyrics(chosenTrack);
    this.applyEffectiveNoteBars(false);
    void this.persistActiveTrackLyrics(chosenTrack);
    this.maybeEnrichJapaneseRomaji(chosenTrack);
    showStageToast(this.refs.toastContainer, 'Lyrics updated!', 'success');
  }

  private applyManualLyrics(track: LyricsTrack): void {
    this.lyricsConfirmedByUser = true;
    this.activeLyricConfidence = 'high';
    this.activeLyricDurationSec = undefined;
    this.activeLyricDurationMismatchReason = null;
    setLyricsConfirmPromptVisible(this.refs, false);
    this.lyricUserOffsetMs = 0;
    saveSongLyricOffsetMs(this.activeSongMetadata?.id, 0);
    this.syncLyricOffsetUi();

    const shouldRomanize = trackShouldAutoRomanize(track, this.activeSongMetadata?.language);
    if (shouldRomanize) {
      this.lyricsOverlay.setShowRomanization(true);
      setTogglePillState(this.refs.romanizationBtn, true, 'sky');
    }

    if (!track.isSynced && track.plainLyrics.trim()) {
      const vocal = this.getActiveVocalMono16k();
      if (vocal && vocal.samples.length > 0) {
        const durationSec =
          this.activeDurationSec > 0 ? this.activeDurationSec : vocal.samples.length / vocal.sampleRate;
        const autoSynced = autoSyncPlainLyricsToVocals(
          track.plainLyrics,
          vocal.samples,
          vocal.sampleRate,
          durationSec,
        );
        this.pendingPlainLyrics = null;
        this.songImport.setPendingPlainLyrics(null);
        this.songImport.setManualLyricsOverride(autoSynced);
        this.activeLyricsTrack = autoSynced;
        this.activeLyricsPlain = autoSynced.plainLyrics;
        this.lyricsOverlay.setTrack(autoSynced, 0);
        this.updateLyricsPresenceUi(autoSynced.lines.length > 0 || autoSynced.plainLyrics.trim().length > 0);
        this.refreshFastModeBarsForLyrics(autoSynced);
        this.applyEffectiveNoteBars(false);
        void this.persistActiveTrackLyrics(autoSynced);
        this.maybeEnrichJapaneseRomaji(autoSynced);
        if (this.aiPrecisionSyncEnabled) {
          void this.startAiPrecisionSync(track.plainLyrics);
          return;
        }
        showStageToast(
          this.refs.toastContainer,
          'Auto-synced pasted lyrics to the vocals. Fine-tune anytime in Settings → Lyric Timing.',
          'success',
        );
        return;
      }

      // No separated vocal stem yet (user pasted plain lyrics while the song is still being prepared)
      this.pendingPlainLyrics = track.plainLyrics.trim();
      this.songImport.setPendingPlainLyrics(this.pendingPlainLyrics);
      this.activeLyricsTrack = track;
      this.activeLyricsPlain = track.plainLyrics;
      this.lyricsOverlay.setTrack(track, 0);
      this.updateLyricsPresenceUi(true);
      this.maybeEnrichJapaneseRomaji(track);
      showStageToast(
        this.refs.toastContainer,
        'Plain lyrics saved — will auto-sync to the vocals as soon as your song is ready.',
        'info',
      );
      return;
    }

    track = this.fitToActiveVocals(track);
    this.pendingPlainLyrics = null;
    this.songImport.setPendingPlainLyrics(null);
    this.songImport.setManualLyricsOverride(track);
    this.activeLyricsTrack = track;
    this.activeLyricsPlain = track.plainLyrics;
    this.lyricsOverlay.setTrack(track, 0);
    this.updateLyricsPresenceUi(track.lines.length > 0 || track.plainLyrics.trim().length > 0);
    this.refreshFastModeBarsForLyrics(track);
    this.applyEffectiveNoteBars(false);
    void this.persistActiveTrackLyrics(track);
    this.maybeEnrichJapaneseRomaji(track);
    showStageToast(
      this.refs.toastContainer,
      `Applied ${track.lines.length} synced lyric lines.`,
      'success',
    );
  }

  /** Re-rank candidates & flag > 5 s duration mismatches against the song's real duration. */
  private evaluateActiveLyricsForSongDuration(songDurationSec: number): void {
    if (!Number.isFinite(songDurationSec) || songDurationSec <= 0) return;
    this.knownSongDurationSec = songDurationSec;

    const current = this.activeLyricsTrack;
    if (!current) return;

    if (
      hasLyricText(current) &&
      !current.vocalSync?.matched &&
      !this.lyricsConfirmedByUser &&
      this.activeLyricCandidates.length > 1
    ) {
      // Another version of the same song may fit better; another artist's song never does.
      const versions = this.activeLyricCandidates.filter((candidate) =>
        isSameSong(
          { artist: current.matchedArtist ?? '', title: current.matchedTitle ?? '' },
          { artist: candidate.artistName, title: candidate.trackName },
        ),
      );
      const best = rerankCandidatesForVideoDuration(versions, songDurationSec)[0];
      if (best && best.id !== current.lrclibId) {
        const currentDelta =
          this.activeLyricDurationSec !== undefined && this.activeLyricDurationSec > 0
            ? Math.abs(songDurationSec - this.activeLyricDurationSec)
            : Infinity;
        const bestDelta =
          best.durationSec !== undefined && best.durationSec > 0
            ? Math.abs(songDurationSec - best.durationSec)
            : Infinity;
        if (currentDelta - bestDelta >= LYRIC_DURATION_MISMATCH_THRESHOLD_SEC) {
          const track = this.fitToActiveVocals(best.track);
          this.activeLyricsTrack = track;
          this.activeLyricDurationSec = best.durationSec;
          this.activeLyricsPlain = track.plainLyrics;
          const shouldRomanize = trackShouldAutoRomanize(track, this.activeSongMetadata?.language);
          if (shouldRomanize) {
            this.lyricsOverlay.setShowRomanization(true);
            setTogglePillState(this.refs.romanizationBtn, true, 'sky');
          }
          this.lyricsOverlay.setTrack(track, this.lyricUserOffsetMs);
          this.lyricsOverlay.update(this.playback.getCurrentTime());
          this.updateLyricsPresenceUi(track.lines.length > 0 || track.plainLyrics.trim().length > 0);
          this.applyEffectiveNoteBars(false);
          if (this.importSnapshot.active) {
            this.songImport.setManualLyricsOverride(track);
          }
          this.maybeEnrichJapaneseRomaji(track);
        }
      }
    }

    const check = checkLyricsDurationMatch(
      this.activeLyricsTrack ?? current,
      this.activeLyricDurationSec,
      songDurationSec,
      LYRIC_DURATION_MISMATCH_THRESHOLD_SEC,
    );
    // Timing that follows this recording's own vocals no longer depends on matching lengths.
    if (this.activeLyricsTrack?.vocalSync?.matched) {
      this.activeLyricDurationMismatchReason = null;
    } else if (check.isMismatch && !this.lyricsConfirmedByUser) {
      this.activeLyricDurationMismatchReason = check.reason;
    } else if (!check.isMismatch) {
      this.activeLyricDurationMismatchReason = null;
    }
    this.syncAmbiguousLyricsPrompt();
  }

  /** Asynchronously enrich Kanji Romaji via lazy `@patdx/kuromoji` without blocking playback. */
  private maybeEnrichJapaneseRomaji(track: LyricsTrack): void {
    const seq = ++this.romajiEnrichmentSeq;
    if (!trackNeedsJapaneseKanjiRomaji(track)) {
      return;
    }
    void enrichLyricsTrackWithJapaneseRomaji(track)
      .then((enriched) => {
        if (seq !== this.romajiEnrichmentSeq) return;
        this.activeLyricsTrack = enriched;
        this.activeLyricsPlain = enriched.plainLyrics;
        if (this.importSnapshot.active) {
          this.songImport.setManualLyricsOverride(enriched);
        }
        this.lyricsOverlay.setTrack(enriched, this.lyricUserOffsetMs);
        this.lyricsOverlay.update(this.playback.getCurrentTime());
        void this.persistActiveTrackLyrics(enriched);
      })
      .catch(() => {
        // Non-fatal: Tier-1 synchronous Kana Romaji remains active if CDN is unreachable.
      });
  }

  /** RoFormer (~166 MB) and AI Precision Sync (~303 MB) need more memory than iOS gives a page. */
  private disableHeavyModelSettings(): void {
    const { advancedSeparationBtn, aiPrecisionSyncBtn } = this.refs;
    for (const btn of [advancedSeparationBtn, aiPrecisionSyncBtn]) {
      btn.disabled = true;
      btn.textContent = 'Unavailable';
      btn.classList.add('opacity-50');
    }
    const reason = 'Needs more memory than iPhone and iPad browsers allow.';
    this.refs.advancedSeparationWarning.textContent = reason;
    this.refs.aiPrecisionSyncWarning.textContent = reason;
  }

  private syncAiPrecisionSettingsUi(): void {
    if (this.refs.aiPrecisionSyncBtn.disabled) return;
    const enabled = this.aiPrecisionSyncEnabled;
    setTogglePillState(this.refs.aiPrecisionSyncBtn, enabled, 'amber');
    this.refs.aiPrecisionSyncBtn.textContent = enabled ? 'On' : 'Off';

    this.refs.aiPrecisionSyncWarning.textContent = this.aiSyncModelCached
      ? 'Saved locally. Uses extra RAM & time to align pasted lyrics word-by-word to the vocals.'
      : 'One-time ~303 MB download. Uses extra RAM & time to align pasted lyrics word-by-word to the vocals.';
    this.refs.aiPrecisionSyncWarning.className = enabled
      ? 'px-2.5 py-1.5 rounded-lg border border-amber-400/60 bg-amber-500/20 text-xs font-medium text-amber-100 leading-snug transition-colors'
      : 'px-2.5 py-1.5 rounded-lg border border-amber-400/25 bg-amber-500/10 text-xs text-amber-200/90 leading-snug transition-colors';

    this.refs.aiSyncCurrentBtn.classList.toggle('hidden', !enabled);
    const hasVocalAudio = Boolean(this.getActiveVocalMono16k()?.samples.length);
    const hasLyrics = this.getActiveLyricsTextForAiSync().length > 0;
    const canResync = enabled && hasVocalAudio && hasLyrics && this.aiSyncAbort === null;
    this.refs.aiSyncCurrentBtn.disabled = !canResync;
    this.refs.aiSyncCurrentBtn.setAttribute('aria-disabled', canResync ? 'false' : 'true');
  }

  private getActiveLyricsTextForAiSync(): string {
    const plain = this.activeLyricsPlain.trim();
    if (plain) return plain;
    if (this.activeLyricsTrack && this.activeLyricsTrack.lines.length > 0) {
      return this.activeLyricsTrack.lines.map((l) => l.text).join('\n').trim();
    }
    return '';
  }

  /** Run opt-in word-by-word AI lyric alignment against the active song's separated vocals. */
  private async startAiPrecisionSync(rawText: string): Promise<void> {
    const trimmed = rawText.trim();
    if (!trimmed) return;

    const vocal = this.getActiveVocalMono16k();
    if (!vocal || vocal.samples.length === 0) {
      showStageToast(this.refs.toastContainer, 'Load a song first to align lyrics to its vocals.', 'warning');
      return;
    }

    this.cancelAiPrecisionSync(false);
    const seq = ++this.aiSyncSeq;
    const targetSongId = this.activeSongMetadata?.id ?? null;
    const abort = new AbortController();
    this.aiSyncAbort = abort;
    this.aiSyncStatusText = 'Syncing lyrics…';
    this.syncAiPrecisionSettingsUi();
    updateImportHud(
      this.refs,
      buildStep5AiSyncSnapshot('Preparing lyric sync…', 8, true, this.activeDurationSec),
    );
    this.refreshLiveStatusPill();

    const durationSec =
      this.activeDurationSec > 0 ? this.activeDurationSec : vocal.samples.length / vocal.sampleRate;

    try {
      const aligned = await alignLyricsTrackWithCtcModel({
        plainOrRawText: trimmed,
        vocalMono16k: vocal.samples,
        sampleRate: vocal.sampleRate,
        durationSec,
        signal: abort.signal,
        onProgress: (p) => {
          if (seq !== this.aiSyncSeq || abort.signal.aborted) return;
          const ui = formatAiSyncProgress(p);
          this.aiSyncStatusText = ui.pillLabel;
          updateImportHud(
            this.refs,
            buildStep5AiSyncSnapshot(ui.message, ui.percent, ui.indeterminate, durationSec),
          );
          this.refreshLiveStatusPill();
        },
      });

      if (seq !== this.aiSyncSeq || abort.signal.aborted) return;
      if (targetSongId !== null && this.activeSongMetadata?.id !== targetSongId) return;

      this.aiSyncAbort = null;
      this.aiSyncStatusText = null;
      this.aiSyncModelCached = true;
      updateImportHud(this.refs, this.importSnapshot);

      this.lyricsConfirmedByUser = true;
      this.activeLyricConfidence = 'high';
      this.activeLyricDurationSec = undefined;
      this.activeLyricDurationMismatchReason = null;
      setLyricsConfirmPromptVisible(this.refs, false);
      this.lyricUserOffsetMs = 0;
      saveSongLyricOffsetMs(this.activeSongMetadata?.id, 0);
      this.syncLyricOffsetUi();

      const shouldRomanize = trackShouldAutoRomanize(aligned, this.activeSongMetadata?.language);
      if (shouldRomanize) {
        this.lyricsOverlay.setShowRomanization(true);
        setTogglePillState(this.refs.romanizationBtn, true, 'sky');
      }

      this.pendingPlainLyrics = null;
      this.songImport.setPendingPlainLyrics(null);
      this.songImport.setManualLyricsOverride(aligned);
      this.activeLyricsTrack = aligned;
      this.activeLyricsPlain = aligned.plainLyrics;
      this.lyricsOverlay.setTrack(aligned, 0);
      this.lyricsOverlay.update(this.playback.getCurrentTime());
      this.updateLyricsPresenceUi(aligned.lines.length > 0 || aligned.plainLyrics.trim().length > 0);
      this.refreshFastModeBarsForLyrics(aligned);
      this.applyEffectiveNoteBars(false);
      void this.persistActiveTrackLyrics(aligned);
      this.maybeEnrichJapaneseRomaji(aligned);
      this.syncAiPrecisionSettingsUi();
      this.refreshLiveStatusPill();
      showStageToast(this.refs.toastContainer, 'Word-by-word lyrics synced and saved!', 'success');
    } catch (err) {
      if (seq !== this.aiSyncSeq) return;
      const isAbort =
        abort.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError') ||
        (err instanceof Error && err.name === 'AbortError');
      this.aiSyncAbort = null;
      this.aiSyncStatusText = null;
      this.syncAiPrecisionSettingsUi();
      updateImportHud(this.refs, this.importSnapshot);
      this.refreshLiveStatusPill();
      if (!isAbort) {
        const msg =
          err instanceof Error && err.message.trim()
            ? err.message
            : 'Could not sync lyrics right now. Your existing lyrics are untouched.';
        showStageToast(this.refs.toastContainer, msg, 'error');
      }
    }
  }

  private cancelAiPrecisionSync(showToast: boolean): void {
    const hadActive = this.aiSyncAbort !== null || this.aiSyncStatusText !== null;
    this.aiSyncSeq += 1;
    if (this.aiSyncAbort) {
      this.aiSyncAbort.abort();
      this.aiSyncAbort = null;
    }
    this.aiSyncStatusText = null;
    this.syncAiPrecisionSettingsUi();
    if (!this.tutorialPreviewingImportHud) {
      updateImportHud(this.refs, this.importSnapshot);
    }
    if (hadActive) {
      this.refreshLiveStatusPill();
      if (showToast) {
        showStageToast(this.refs.toastContainer, 'Lyric sync canceled.', 'info');
      }
    }
  }

  private syncAmbiguousLyricsPrompt(): void {
    const needsReview =
      !this.lyricsConfirmedByUser &&
      (this.activeLyricConfidence === 'ambiguous' || this.activeLyricDurationMismatchReason !== null);
    const reason = hasLyricText(this.activeLyricsTrack)
      ? this.activeLyricDurationMismatchReason
      : 'Not sure which song this is — choose the right lyrics or paste your own?';
    setLyricsConfirmPromptVisible(this.refs, needsReview, reason);
    updateTrackLyricsPill(this.refs, this.hasLoadedLyrics, needsReview);
  }

  private setLyricOffsetMs(ms: number): void {
    if (!Number.isFinite(ms)) return;
    const clamped = Math.max(
      -LYRIC_OFFSET_LIMIT_MS,
      Math.min(LYRIC_OFFSET_LIMIT_MS, Math.round(ms / 100) * 100),
    );
    this.lyricUserOffsetMs = clamped;
    saveSongLyricOffsetMs(this.activeSongMetadata?.id, clamped);
    this.syncLyricOffsetUi();
    this.lyricsOverlay.setUserOffsetMs(clamped);
    this.lyricsOverlay.update(this.playback.getCurrentTime());
    this.applyEffectiveNoteBars(false);
  }

  private syncLyricOffsetUi(): void {
    this.refs.lyricOffsetSlider.value = `${this.lyricUserOffsetMs}`;
    setSignedSecText(this.refs.lyricOffsetValueEl, this.lyricUserOffsetMs);
    this.refs.lyricOffsetValueEl.className =
      this.lyricUserOffsetMs !== 0
        ? 'font-mono tabular-nums text-xs text-violet-300'
        : 'font-mono tabular-nums text-xs text-zinc-300';
    this.refs.lyricOffsetResetBtn.classList.toggle('hidden', this.lyricUserOffsetMs === 0);
  }

  /** Persist newly provided or Romaji-enriched lyrics back into browser Saved Songs storage. */
  private async persistActiveTrackLyrics(lyrics: LyricsTrack): Promise<void> {
    const metadata = this.activeSongMetadata;
    const buffers = this.activeTrackBuffers;
    if (!metadata || !buffers) {
      return;
    }
    const pitchBars = this.rawNoteBars.length > 0 ? this.rawNoteBars : this.activeNoteBars;
    try {
      if (await this.cache.updateLyrics(metadata.id, this.activeModelId, lyrics, pitchBars)) {
        await this.refreshCacheUi(false);
        return;
      }
      const instL = buffers.instrumental.getChannelData(0);
      const instR =
        buffers.instrumental.numberOfChannels > 1 ? buffers.instrumental.getChannelData(1) : instL;
      const vocL = buffers.vocals.getChannelData(0);
      const vocR = buffers.vocals.numberOfChannels > 1 ? buffers.vocals.getChannelData(1) : vocL;
      await this.cache.saveSong({
        metadata,
        modelId: this.activeModelId,
        sampleRate: buffers.instrumental.sampleRate,
        instrumentalLeft: instL,
        instrumentalRight: instR,
        vocalLeft: vocL,
        vocalRight: vocR,
        lyrics,
        pitchBars,
      });
      await this.refreshCacheUi(false);
    } catch {
      // Non-fatal: browser storage may be unavailable in private browsing.
    }
  }

  private refreshFastModeBarsForLyrics(track: LyricsTrack): void {
    if (!this.activeTrackIsFastMode || !this.activeVocalMono16k || !track.isSynced || track.lines.length === 0) {
      return;
    }
    const refreshed = extractMelodyFromVocalStem(
      this.activeVocalMono16k.samples,
      this.activeVocalMono16k.sampleRate,
      0,
      {
        includeRapBars: false,
        clarityMin: this.melodyClarityMin,
      },
    );
    this.setNoteBars(refreshed.bars, true);
  }

  /** Re-extract raw Melody Ribbon bars live (~30 ms) when the user adjusts the Melody Clarity slider. */
  private reextractActiveMelodyLive(): void {
    if (!this.activeVocalMono16k || this.activeVocalMono16k.samples.length === 0) {
      return;
    }
    const refreshed = extractMelodyFromVocalStem(
      this.activeVocalMono16k.samples,
      this.activeVocalMono16k.sampleRate,
      0,
      {
        includeRapBars: !this.activeTrackIsFastMode,
        clarityMin: this.melodyClarityMin,
      },
    );
    this.rawNoteBars = refreshed.bars;
    this.applyEffectiveNoteBars(false);
  }

  private updateLyricsPresenceUi(hasLyrics: boolean): void {
    this.hasLoadedLyrics = hasLyrics;
    const needsReview =
      !this.lyricsConfirmedByUser &&
      (this.activeLyricConfidence === 'ambiguous' || this.activeLyricDurationMismatchReason !== null);
    updateTrackLyricsPill(this.refs, hasLyrics, needsReview);
    this.syncAiPrecisionSettingsUi();
    if ((hasLyrics || this.hasLoadedTrack) && this.refs.trackArtistEl.textContent?.includes('open Saved')) {
      this.refs.trackArtistEl.textContent = '';
    }
  }

  private setNoteBars(bars: readonly NoteBar[], resetVisuals: boolean): void {
    this.rawNoteBars = bars;
    this.applyEffectiveNoteBars(resetVisuals);
  }

  /** Non-destructively gate raw melody bars to synced lyric windows (`±0.65 s` padding). */
  private applyEffectiveNoteBars(resetVisuals: boolean): void {
    const effective =
      this.activeLyricsTrack?.isSynced && this.activeLyricsTrack.lines.length > 0
        ? filterBarsToLyricWindows(
            this.rawNoteBars,
            this.activeLyricsTrack.lines,
            this.lyricUserOffsetMs,
            0.65,
          )
        : this.rawNoteBars;
    this.activeNoteBars = effective;
    this.scoring.setNoteBars(effective);
    this.simSinger.setNoteBars(effective);
    this.pitchCanvas.setNoteBars(effective, resetVisuals);
  }

  private mountLocalVideo(video: Blob): void {
    this.unmountBackdrop();
    this.backdrop = new LocalVideoBackdrop(this.refs.videoBackdropMount, video, (status) =>
      this.setVideoStatus(status),
    );
  }

  /** Restore a saved song's picture: its uploaded video, or YouTube for older saved links. */
  private mountSavedBackdrop(metadata: SongMetadata, video: Blob | null): void {
    if (video) {
      this.mountLocalVideo(video);
    } else if (metadata.youtubeVideoId) {
      void this.mountYouTubeBackdrop(metadata.youtubeVideoId);
    } else {
      this.unmountBackdrop();
    }
  }

  /** Remove any backdrop and fall back to the ambient stage. */
  private unmountBackdrop(): void {
    this.backdropSeq += 1;
    this.backdrop?.destroy();
    this.backdrop = null;
    this.refs.videoBackdropMount.replaceChildren();
    this.refs.videoBackdropLayer.style.opacity = '0';
    this.setVideoStatus('ambient-fallback');
  }

  private async mountYouTubeBackdrop(videoId: string): Promise<void> {
    this.unmountBackdrop();
    const mySeq = this.backdropSeq;
    const inner = document.createElement('div');
    inner.className = 'w-full h-full';
    this.refs.videoBackdropMount.appendChild(inner);

    const player = new YouTubeBackgroundPlayer({
      onStatusChange: (status) => {
        if (this.backdropSeq === mySeq) this.setVideoStatus(status);
      },
    });
    this.backdrop = player;

    // Guard against blocked/offline YouTube IFrame script hanging indefinitely
    window.setTimeout(() => {
      if (this.backdropSeq === mySeq && this.videoStatus === 'loading') {
        this.setVideoStatus('ambient-fallback');
      }
    }, YT_AMBIENT_FALLBACK_TIMEOUT_MS);

    try {
      await player.mount(inner, videoId);
      if (this.backdropSeq === mySeq && this.playback.getIsPlaying()) player.play();
    } catch {
      if (this.backdropSeq === mySeq) this.setVideoStatus('ambient-fallback');
    }
  }

  private setVideoStatus(status: VideoPlaybackStatus): void {
    this.videoStatus = status === 'error' ? 'ambient-fallback' : status;
    this.refreshLiveStatusPill();
  }

  private isBackdropUnavailable(): boolean {
    return this.backdrop?.isUnavailable() ?? true;
  }

  private refreshLiveStatusPill(): void {
    const isPlaying = this.playback.getIsPlaying();
    const videoStatus: VideoPlaybackStatus =
      isPlaying && this.videoStatus === 'playing' && this.isBackdropUnavailable()
        ? 'ambient-fallback'
        : this.videoStatus;

    const pillState = deriveLiveStatusPill({
      songImport: this.importSnapshot,
      isPlaying,
      isLoadingTrack: this.isLoadingTrack,
      hasStartedPlayback: this.hasStartedPlayback,
      hasLoadedTrack: this.hasLoadedTrack,
      videoStatus,
      backgroundModel: this.backgroundModelStatus,
      aiSyncLabel: this.aiSyncStatusText,
    });

    const key = `${pillState.tone}|${pillState.pulse ? 1 : 0}|${pillState.spinning ? 1 : 0}|${pillState.label}`;
    if (key === this.lastRenderedPillKey) {
      return;
    }
    this.lastRenderedPillKey = key;
    updateLiveStatusPill(this.refs, pillState);
  }

  private applyPitchCue(result: Parameters<typeof derivePitchCue>[0]): void {
    const cue = derivePitchCue(result);
    const key = `${cue.tone}|${cue.label}`;
    if (key === this.lastRenderedCueKey) {
      return;
    }
    this.lastRenderedCueKey = key;
    updatePitchCueBadge(this.refs, cue);
  }

  private setAmbientThumbnail(url?: string): void {
    this.activeThumbnailUrl = url;
    if (!url || !this.videoBackgroundVisible) {
      this.refs.ambientThumbnail.style.opacity = '0';
      return;
    }
    this.refs.ambientThumbnail.src = url;
    this.refs.ambientThumbnail.style.opacity = '0.24';
  }

  private applyVideoBackgroundVisibility(): void {
    this.refs.videoBackdropLayer.classList.toggle('hidden', !this.videoBackgroundVisible);
    this.refs.ambientThumbnail.classList.toggle('hidden', !this.videoBackgroundVisible);
    if (!this.videoBackgroundVisible) {
      this.refs.videoBackdropLayer.style.opacity = '0';
      this.refs.ambientThumbnail.style.opacity = '0';
      return;
    }
    this.refs.videoBackdropLayer.style.opacity = this.isBackdropUnavailable() ? '0' : '1';
    this.setAmbientThumbnail(this.activeThumbnailUrl);
  }

  private async startPlayback(): Promise<void> {
    this.hasStartedPlayback = true;
    await this.playback.play();
    this.backdrop?.play();
    this.wasPlayingLastFrame = true;
    updatePlayPauseButton(this.refs, 'playing');
    this.refreshLiveStatusPill();
  }

  private async togglePlayPause(): Promise<void> {
    if (this.playback.getIsPlaying()) {
      this.wasPlayingLastFrame = false;
      await this.playback.pause();
      this.backdrop?.pause();
      updatePlayPauseButton(this.refs, this.hasLoadedTrack ? 'ready' : 'idle');
      this.applyPitchCue(null);
      this.refreshLiveStatusPill();
    } else {
      if (!this.hasLoadedTrack && this.playback.getDuration() <= 0) {
        return;
      }
      if (this.autoResumeMicOnPlay && !this.micSession.isActive() && !this.simSinger.isEnabled()) {
        this.autoResumeMicOnPlay = false;
        setMicReadyPromptVisible(this.refs, false);
        void this.micSession.toggle();
      }
      await this.startPlayback();
    }
  }

  private async handleMicToggle(allowToggleOff: boolean): Promise<void> {
    this.autoResumeMicOnPlay = false;
    setMicReadyPromptVisible(this.refs, false);
    if (!allowToggleOff && this.micSession.isActive()) {
      return;
    }
    // Both must start from this tap: the microphone request, and the sound that follows it.
    const pendingMic = this.micSession.toggle();
    void this.playback.wake();
    const micNowActive = await pendingMic;
    if (
      micNowActive &&
      this.hasLoadedTrack &&
      this.playback.getDuration() > 0 &&
      !this.importSnapshot.active &&
      !this.playback.getIsPlaying()
    ) {
      await this.startPlayback();
    }
  }

  private seekTo(timeSec: number): void {
    this.playback.seek(timeSec);
    this.simSinger.resetClock();
    this.pitchCanvas.clearLiveState();
    this.backdrop?.syncToMasterClock(timeSec);
    this.lyricsOverlay.update(timeSec);
    this.refs.currentTimeEl.textContent = formatTime(timeSec);
    this.refs.scrubSlider.value = timeSec.toFixed(2);
    this.applyPitchCue(null);
  }

  private handleSingerSample(sample: MicPitchSample): void {
    if (!this.playback.getIsPlaying()) return;
    const result = this.scoring.evaluateSample(sample);
    this.pitchCanvas.recordSingerFrame(sample, result);
    updateScoreHud(this.refs, this.scoring.getState());
    this.applyPitchCue(result);
  }

  private setMonitorMode(mode: PlaybackMonitorMode): void {
    this.playback.setPlaybackMode(mode);
    const isOrig = mode === 'original';
    this.refs.modeKaraokeBtn.className = isOrig
      ? 'px-2.5 py-1 rounded-lg text-zinc-400 hover:text-white transition cursor-pointer'
      : 'px-2.5 py-1 rounded-lg bg-violet-600 text-white transition cursor-pointer';
    this.refs.modeOriginalBtn.className = isOrig
      ? 'px-2.5 py-1 rounded-lg bg-sky-600 text-white transition cursor-pointer'
      : 'px-2.5 py-1 rounded-lg text-zinc-400 hover:text-white transition cursor-pointer';
  }

  private async refreshCacheUi(openModalAfter: boolean): Promise<void> {
    const available = await this.cache.isAvailable();
    const entries = available ? await this.cache.listCachedSongs() : [];
    this.refs.cacheCountBadge.textContent = `${entries.length}`;
    this.lyricsOverlay.setCachedSongCount(entries.length);
    if (openModalAfter) this.modals.openCacheModal(entries, available);
    else this.modals.renderCacheEntries(entries, available);
  }

  private wireControls(): void {
    bindStageControls(this.refs, {
      onChooseSongFile: (file) => {
        this.setSettingsOpen(false);
        this.clearStage();
        this.refs.songFileNameEl.textContent = file.name;
        void this.songImport.startFromFile(file, this.resolveActiveModelUrl(), this.advancedSeparation);
      },
      onTogglePlayPause: () => void this.togglePlayPause(),
      onJumpToVocals: () => this.seekTo(Math.max(0, this.activeVocalEntrySec - 0.8)),
      onScrubStart: () => {
        this.isScrubbing = true;
      },
      onScrubCommit: (sec) => {
        this.isScrubbing = false;
        this.seekTo(sec);
      },
      onGuideVocalChange: (ratio) => this.playback.setGuideVocalLevel(ratio),
      onMonitorModeChange: (mode) => this.setMonitorMode(mode),
      onToggleMic: () => void this.handleMicToggle(true),
      onToggleSimulatedSinging: () => {
        const next = !this.simSinger.isEnabled();
        this.simSinger.setEnabled(next);
        setTogglePillState(this.refs.simSingingBtn, next, 'emerald');
        if (next) {
          this.autoResumeMicOnPlay = false;
          setMicReadyPromptVisible(this.refs, false);
          showStageToast(
            this.refs.toastContainer,
            'Simulated singer enabled — press Play to see live pitch scoring!',
            'info',
          );
        } else {
          this.applyPitchCue(null);
        }
      },
      onToggleMelody: () => {
        this.showMelody = !this.showMelody;
        this.refs.melodyPanel.classList.toggle('hidden', !this.showMelody);
        this.refs.lyricsMount.dataset['cinemaExpanded'] = this.showMelody ? 'false' : 'true';
        setTogglePillState(this.refs.toggleMelodyBtn, this.showMelody, 'violet');
      },
      onToggleScore: () => {
        this.showScore = !this.showScore;
        this.refs.scoreHud.classList.toggle('hidden', !this.showScore);
        setTogglePillState(this.refs.toggleScoreBtn, this.showScore, 'emerald');
      },
      onToggleVideoBackground: () => {
        this.videoBackgroundVisible = !this.videoBackgroundVisible;
        setTogglePillState(this.refs.toggleVideoBgBtn, this.videoBackgroundVisible, 'sky');
        this.applyVideoBackgroundVisibility();
      },
      onToggleSpeakerMode: () => this.micSession.toggleSpeakerMode(),
      onToggleAdvancedSeparation: () => {
        this.advancedSeparation = !this.advancedSeparation;
        setTogglePillState(this.refs.advancedSeparationBtn, this.advancedSeparation, 'amber');
        this.refs.advancedSeparationBtn.textContent = this.advancedSeparation
          ? 'On · RoFormer'
          : 'Off';
        this.refs.customModelGroup.classList.toggle('hidden', !this.advancedSeparation);
        this.refs.advancedSeparationWarning.textContent = this.advancedSeparation
          ? 'Warning: RoFormer (~166 MB) uses significantly more RAM and takes much longer to download & separate.'
          : 'Standard AI (~64 MB, cached once). Turn on for RoFormer (~166 MB) — uses significantly more RAM and takes much longer to download & separate.';
        this.refs.advancedSeparationWarning.className = this.advancedSeparation
          ? 'px-2.5 py-1.5 rounded-lg border border-amber-400/60 bg-amber-500/20 text-xs font-medium text-amber-100 leading-snug transition-colors'
          : 'px-2.5 py-1.5 rounded-lg border border-amber-400/25 bg-amber-500/10 text-xs text-amber-200/90 leading-snug transition-colors';
        if (this.advancedSeparation) {
          showStageToast(
            this.refs.toastContainer,
            'RoFormer AI enabled (~166 MB) — uses significantly more RAM and takes much longer to download & separate.',
            'warning',
          );
        }
        void this.songImport.preloadModel(this.resolveActiveModelUrl(), this.advancedSeparation);
      },
      onAdvancedModelUrlChange: (url) => {
        this.modals.saveOnnxModelUrl(url);
        if (this.advancedSeparation && url) {
          void this.songImport.preloadModel(url, true);
        }
      },
      onToggleAiPrecisionSync: () => {
        this.aiPrecisionSyncEnabled = !this.aiPrecisionSyncEnabled;
        saveAiPrecisionSync(this.aiPrecisionSyncEnabled);
        this.songImport.setAiPrecisionSyncEnabled(this.aiPrecisionSyncEnabled);
        this.syncAiPrecisionSettingsUi();
        if (this.aiPrecisionSyncEnabled && !this.aiSyncModelCached) {
          void isCtcModelCached()
            .then((cached) => {
              this.aiSyncModelCached = cached;
              this.syncAiPrecisionSettingsUi();
            })
            .catch(() => undefined);
        }
      },
      onResyncCurrentSongNow: () => {
        const rawText = this.getActiveLyricsTextForAiSync();
        if (!rawText) return;
        this.setSettingsOpen(false);
        void this.startAiPrecisionSync(rawText);
      },
      onToggleOctaveInvariant: () => {
        this.octaveInvariant = !this.octaveInvariant;
        this.scoring.updateConfig({ octaveInvariant: this.octaveInvariant });
        this.pitchCanvas.setPitchOptions({ octaveInvariant: this.octaveInvariant });
        setTogglePillState(this.refs.octaveBtn, this.octaveInvariant, 'violet');
      },
      onToggleRomanization: () => {
        const next = !this.lyricsOverlay.getShowRomanization();
        this.lyricsOverlay.setShowRomanization(next);
        setTogglePillState(this.refs.romanizationBtn, next, 'sky');
        this.lyricsOverlay.update(this.playback.getCurrentTime());
      },
      onScrimOpacityChange: (opacity) => {
        this.refs.scrimLayer.style.background = buildStageScrimBackground(opacity);
        this.refs.scrimLayer.style.opacity = '1';
      },
      onNudgeMicLatencyMs: (delta) => this.micSession.nudgeLatencyMs(delta),
      onSetMicLatencyMs: (ms) => this.micSession.setLatencyMs(ms),
      onNudgeLyricOffsetMs: (delta) => this.setLyricOffsetMs(this.lyricUserOffsetMs + delta),
      onSetLyricOffsetMs: (ms) => this.setLyricOffsetMs(ms),
      onMelodyClarityChange: (clarityMin) => {
        const clamped = Math.max(0.4, Math.min(0.85, Math.round(clarityMin * 100) / 100));
        this.melodyClarityMin = clamped;
        saveMelodyClarity(clamped);
        this.songImport.setMelodyClarityMin(clamped);
        this.reextractActiveMelodyLive();
      },
      onOpenLyricsModal: () => this.openLyricsPickerModal(),
      onOpenCacheModal: () => {
        this.setSettingsOpen(false);
        void this.refreshCacheUi(true);
      },
      onToggleSettings: () => this.setSettingsOpen(!this.settingsOpen),
      onReplayTutorial: () => {
        this.setSettingsOpen(false);
        this.tutorialTour.start(0);
      },
      onMicPromptEnable: () => void this.handleMicToggle(false),
      onMicPromptDismiss: () => {
        setMicReadyPromptVisible(this.refs, false);
      },
      onLyricsPromptChoose: () => this.openLyricsPickerModal(),
      onLyricsPromptKeep: () => {
        this.lyricsConfirmedByUser = true;
        this.activeLyricConfidence = 'high';
        this.activeLyricDurationMismatchReason = null;
        setLyricsConfirmPromptVisible(this.refs, false);
        updateTrackLyricsPill(this.refs, this.hasLoadedLyrics, false);
        if (hasLyricText(this.activeLyricsTrack)) {
          this.activeLyricsTrack = { ...this.activeLyricsTrack, confirmedByUser: true };
          if (this.importSnapshot.active) this.songImport.setManualLyricsOverride(this.activeLyricsTrack);
          void this.persistActiveTrackLyrics(this.activeLyricsTrack);
        }
      },
      onImportFinishEarly: () => this.songImport.finishEarly(),
      onImportCancel: () => {
        if (this.aiSyncAbort !== null) {
          this.cancelAiPrecisionSync(true);
          return;
        }
        this.songImport.cancelImport();
        this.clearStage();
      },
    });
  }

  /** Unload the current song and return the stage to its empty state. */
  private clearStage(): void {
    this.cancelAiPrecisionSync(false);
    this.playback.unload();
    this.unmountBackdrop();
    this.hasLoadedTrack = false;
    this.hasStartedPlayback = false;
    this.wasPlayingLastFrame = false;
    this.activeSongMetadata = null;
    this.activeTrackBuffers = null;
    this.activeVocalMono16k = null;
    this.activeDurationSec = 0;
    this.pendingPlainLyrics = null;
    this.activeLyricsTrack = null;
    this.activeLyricsPlain = '';
    this.romajiEnrichmentSeq += 1;
    this.activeLyricCandidates = [];
    this.activeLyricConfidence = 'none';
    this.activeLyricDurationSec = undefined;
    this.activeLyricDurationMismatchReason = null;
    this.knownSongDurationSec = 0;
    this.lyricsConfirmedByUser = false;
    this.lyricUserOffsetMs = 0;
    this.syncLyricOffsetUi();
    this.lyricsOverlay.setHasActiveSong(false);
    this.lyricsOverlay.setTrack(null, 0);
    this.updateLyricsPresenceUi(false);
    this.setNoteBars([], true);
    setMicReadyPromptVisible(this.refs, false);
    setLyricsConfirmPromptVisible(this.refs, false);
    updatePlayPauseButton(this.refs, 'idle');
    this.setAmbientThumbnail(undefined);
    this.refs.trackTitleEl.textContent = EMPTY_STAGE_TITLE;
    this.refs.trackArtistEl.textContent = EMPTY_STAGE_HINT;
    this.refs.trackSourceBadge.classList.add('hidden');
    this.refs.durationEl.textContent = formatTime(0);
    this.refs.songFileNameEl.textContent = FILE_PICKER_HINT;
    this.refreshLiveStatusPill();
  }

  private setSettingsOpen(open: boolean): void {
    if (this.settingsOpen === open) return;
    this.settingsOpen = open;
    this.refs.settingsMenu.classList.toggle('hidden', !open);
    this.refs.settingsBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    this.refs.settingsBtn.className = open
      ? 'w-9 h-9 rounded-xl bg-violet-500/25 border border-violet-400/60 text-violet-100 inline-flex items-center justify-center transition cursor-pointer'
      : 'w-9 h-9 rounded-xl bg-zinc-900/90 hover:bg-zinc-800 border border-white/12 text-zinc-200 hover:text-white inline-flex items-center justify-center transition cursor-pointer';
  }

  private startRenderLoop(): void {
    const tick = (nowMs: number): void => {
      const songTime = this.playback.getCurrentTime();
      const playing = this.playback.getIsPlaying();

      if (playing && this.simSinger.isEnabled()) {
        for (const sample of this.simSinger.step(songTime)) {
          this.handleSingerSample(sample);
        }
      }

      if (this.showMelody) {
        this.pitchCanvas.render(songTime);
      }
      this.lyricsOverlay.update(songTime);

      if (!this.isScrubbing) {
        this.refs.currentTimeEl.textContent = formatTime(songTime);
        this.refs.scrubSlider.value = songTime.toFixed(2);
      }
      if (!playing && this.wasPlayingLastFrame) {
        this.wasPlayingLastFrame = false;
        updatePlayPauseButton(this.refs, this.hasLoadedTrack ? 'ready' : 'idle');
        this.backdrop?.pause();
        this.applyPitchCue(null);
        if (this.micSession.isActive()) {
          this.micSession.stop();
          this.autoResumeMicOnPlay = true;
          showStageToast(
            this.refs.toastContainer,
            'Song finished — microphone turned off.',
            'info',
          );
        }
        this.refreshLiveStatusPill();
      } else if (playing) {
        this.wasPlayingLastFrame = true;
      }

      if (nowMs - this.lastVideoSyncMs >= VIDEO_SYNC_INTERVAL_MS) {
        this.lastVideoSyncMs = nowMs;
        if (playing) this.backdrop?.syncToMasterClock(songTime);
        this.refs.videoBackdropLayer.style.opacity =
          this.videoBackgroundVisible && !this.isBackdropUnavailable() ? '1' : '0';
        this.refreshLiveStatusPill();
      }

      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }
}

function describeStageLoadingMessage(snap: ImportSnapshot): string | null {
  switch (snap.status) {
    case 'reading-file':
      return 'Reading your file…';
    case 'loading-model':
      return 'Loading vocal removal model…';
    case 'separating':
      return 'Removing vocals…';
    case 'syncing':
      return 'Syncing lyrics…';
    case 'idle':
    case 'error':
      return null;
  }
}

/** Timed lyrics found online that the current method has not yet fitted to the vocals. */
function needsVocalSync(track: LyricsTrack): boolean {
  return track.source === 'lrclib' && track.isSynced && (track.vocalSync?.version ?? 0) < VOCAL_SYNC_VERSION;
}

/** Length of the whole song, even when the user stopped early and only its start was prepared. */
function songLengthSec(metadata: SongMetadata): number {
  return metadata.fullDurationSec ?? metadata.durationSec;
}

function loadSavedMelodyClarity(): number {
  try {
    const raw = window.localStorage.getItem(MELODY_CLARITY_STORAGE_KEY);
    if (!raw) return DEFAULT_OFFLINE_CLARITY_MIN;
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return DEFAULT_OFFLINE_CLARITY_MIN;
    return Math.max(0.4, Math.min(0.85, Math.round(parsed * 100) / 100));
  } catch {
    return DEFAULT_OFFLINE_CLARITY_MIN;
  }
}

function saveMelodyClarity(value: number): void {
  try {
    window.localStorage.setItem(MELODY_CLARITY_STORAGE_KEY, value.toFixed(2));
  } catch {
    // Ignore storage quota / private browsing errors.
  }
}

function loadSavedAiPrecisionSync(): boolean {
  try {
    return window.localStorage.getItem(AI_PRECISION_SYNC_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

function saveAiPrecisionSync(enabled: boolean): void {
  try {
    window.localStorage.setItem(AI_PRECISION_SYNC_STORAGE_KEY, enabled ? '1' : '0');
  } catch {
    // Ignore storage quota / private browsing errors.
  }
}

function loadSavedSongLyricOffsetMs(songId: string | undefined): number {
  if (!songId) return 0;
  try {
    const raw = window.localStorage.getItem(`${LYRIC_OFFSET_STORAGE_PREFIX}${songId}`);
    if (!raw) return 0;
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return 0;
    return Math.max(
      -LYRIC_OFFSET_LIMIT_MS,
      Math.min(LYRIC_OFFSET_LIMIT_MS, Math.round(parsed / 100) * 100),
    );
  } catch {
    return 0;
  }
}

function saveSongLyricOffsetMs(songId: string | undefined, ms: number): void {
  if (!songId) return;
  try {
    const key = `${LYRIC_OFFSET_STORAGE_PREFIX}${songId}`;
    if (ms === 0) {
      window.localStorage.removeItem(key);
    } else {
      window.localStorage.setItem(key, `${ms}`);
    }
  } catch {
    // Ignore storage quota / private browsing errors.
  }
}

function extractCombinedTrackText(track: LyricsTrack): string {
  const lineText = track.lines.map((l) => l.text).join(' ');
  return `${lineText} ${track.plainLyrics}`.trim();
}

function trackShouldAutoRomanize(track: LyricsTrack, languageHint?: string): boolean {
  if (languageHint === 'ko' || languageHint === 'ja') return true;
  const combined = extractCombinedTrackText(track);
  if (!combined) return false;
  return /[\uac00-\ud7a3]/.test(combined) || containsJapaneseScript(combined);
}

function trackNeedsJapaneseKanjiRomaji(track: LyricsTrack): boolean {
  const combined = extractCombinedTrackText(track);
  if (!combined || !containsJapaneseScript(combined) || !containsKanji(combined)) {
    return false;
  }
  const hasAlphabeticWordRomaji = track.lines.some((line) =>
    line.words.some((w) => Boolean(w.romanized && /[a-z]/i.test(w.romanized))),
  );
  return !hasAlphabeticWordRomaji;
}

function resolveCandidateDurationForTrack(
  track: LyricsTrack,
  candidates: readonly LyricMatchCandidate[],
): number | undefined {
  if (track.lrclibId !== undefined) {
    const matched = candidates.find((c) => c.id === track.lrclibId);
    if (matched?.durationSec && matched.durationSec > 0) {
      return matched.durationSec;
    }
  }
  if (track.source.startsWith('lrclib')) {
    const top = candidates[0];
    if (top?.durationSec && top.durationSec > 0) {
      return top.durationSec;
    }
  }
  return undefined;
}

/**
 * Self-heal already-cached songs whose lyrics were previously over-shifted past the end
 * of the audio by a spurious positive SponsorBlock intro offset (e.g. Adana Merkez `+16 s`).
 */
export function repairOvershiftedLyricsTrack(
  track: LyricsTrack,
  durationSec: number,
): LyricsTrack {
  if (!track.isSynced || track.lines.length === 0 || track.offsetMs <= 0 || durationSec <= 0) {
    return track;
  }
  const lastLine = track.lines[track.lines.length - 1];
  if (!lastLine) return track;
  const offsetSec = track.offsetMs / 1000;
  if (lastLine.end > durationSec + 3.0 && lastLine.end - offsetSec <= durationSec + 3.0) {
    return {
      ...applyOffsetToTrack(track, -track.offsetMs),
      offsetMs: 0,
    };
  }
  return track;
}

function buildStep5AiSyncSnapshot(
  message: string,
  percent: number,
  indeterminate: boolean,
  durationSec: number,
): ImportSnapshot {
  return {
    active: true,
    status: 'syncing',
    modelReady: true,
    lyricsReady: true,
    fileReady: true,
    message,
    separatedSec: durationSec,
    totalDurationSec: durationSec,
    modelId: 'mdx-voc-ft-webgpu',
    isPreviewDsp: false,
    aiSyncProgress: { message, percent, indeterminate },
  };
}

function formatAiSyncProgress(p: CtcAlignProgress): {
  readonly message: string;
  readonly pillLabel: string;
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
        pillLabel: `Syncing lyrics (${pct}%)…`,
        percent: Math.max(4, pct),
        indeterminate: false,
      };
    }
    return {
      message: 'Downloading lyric sync model…',
      pillLabel: 'Syncing lyrics…',
      percent: 15,
      indeterminate: true,
    };
  }
  if (p.phase === 'compiling') {
    return {
      message: 'Preparing lyric sync model…',
      pillLabel: 'Syncing lyrics…',
      percent: 100,
      indeterminate: true,
    };
  }
  return {
    message: `Aligning lyrics to vocals (${pct}%)…`,
    pillLabel: `Syncing lyrics (${pct}%)…`,
    percent: Math.max(6, pct),
    indeterminate: false,
  };
}
