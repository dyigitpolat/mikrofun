/**
 * Public barrel exports for the `src/audio/` feature module.
 */

export {
  YT_PLAYER_STATE,
  YouTubeBackgroundPlayer,
  mapYouTubePlayerState,
  shouldSeekVideoForDrift,
} from './youtube';
export type { BackgroundPlayerOptions } from './youtube';

export { LocalVideoBackdrop } from './videoBackdrop';
export type { VideoBackdrop } from './videoBackdrop';

export {
  MAX_SONG_DURATION_SEC,
  computeFileSongId,
  decodeSongFile,
  inspectMediaFile,
  planSongChunks,
} from './mediaFile';
export type { MediaFileInfo, SongChunkSpan } from './mediaFile';

export { StemBuilder, createCrossfadeWindow, downsampleStereoTo16kMono } from './overlapAdd';

export { detectDevice } from './deviceProfile';
export type { DeviceProfile } from './deviceProfile';
export { ChunkSeparator, isWebGpuAvailable, separateMidSideChunk } from './separator';
export type { SeparatorInitOptions, SeparatorStatus } from './separator';
export type { SeparationWorkerRequest, SeparationWorkerResponse } from './separation.worker';

export {
  DEFAULT_MDX_VOC_FT_URL,
  DEFAULT_MDX_VOC_FT_URLS,
  MDX_CHUNK_SIZE,
  MDX_COMPENSATE,
  MDX_DEFAULT_OVERLAP,
  MDX_DIM_F,
  MDX_DIM_T,
  MDX_HOP_LENGTH,
  MDX_N_FFT,
  MDX_SAMPLE_RATE,
  MDX_SHORT_DIM_T,
  MDX_TRIM,
  fft7680,
  ifft7680,
  mdxStftForward,
  mdxStftInverse,
  mdxWindowSamples,
  resampleChannelCubic,
  resampleStereo,
  runMdxSegmented,
} from './mdxStft';

export {
  DEFAULT_ROFORMER_URL,
  ROFORMER_CHUNK_SIZE,
  ROFORMER_DEFAULT_OVERLAP,
  ROFORMER_DIM_F,
  ROFORMER_DIM_T,
  ROFORMER_FEATURES,
  ROFORMER_HOP_LENGTH,
  ROFORMER_MASK_ELEMENTS,
  ROFORMER_MASK_FREQ_STEREO,
  ROFORMER_N_FFT,
  ROFORMER_SAMPLE_RATE,
  ROFORMER_TRIM,
  roformerApplyComplexMaskAndIstft,
  roformerStftForward,
  runRoformerSegmented,
} from './roformerStft';

export { SongOpfsCache, buildCacheKey } from './opfsCache';
export type { CachedSongData, CachedSongSaveInput } from './opfsCache';

export { claimPlaybackSession, setMicrophoneInUse } from './audioSession';
export { KaraokePlaybackEngine } from './playbackEngine';
export type { PlaybackMonitorMode, TrackAudioBuffers, TrackAudioUrls } from './playbackEngine';
