/**
 * Barrel export for the `src/lyrics/` feature module.
 *
 * Provides YouTube metadata cleanup, LRC/ELRC/`lyricsfile` parsing, browser-direct
 * LRCLIB + SponsorBlock lookup, multilingual romanization (incl. Korean Hangul),
 * bleed-adaptive vocal-activity drift detection, and CTC Viterbi forced alignment.
 */

export {
  cleanChannelName,
  cleanYouTubeTitle,
  foldToAscii,
  coreTitle,
  stringSimilarity,
} from './titleCleaner';

export {
  applyOffsetToTrack,
  interpolateLineWords,
  parseLrc,
  parseLyricsfileYaml,
} from './lrcParser';

export {
  LYRIC_DURATION_MISMATCH_THRESHOLD_SEC,
  checkLyricsDurationMatch,
  createManualLyricsTrack,
  fetchSponsorBlockIntro,
  fetchLyricsIdentity,
  isSameSong,
  lookupLyrics,
  parseSponsorBlockSegments,
  rerankCandidatesForVideoDuration,
  scoreLrclibCandidate,
  type FetchLike,
  type LrclibCandidateRecord,
  type LyricDurationCheck,
  type SponsorBlockIntroResult,
} from './lrclibClient';

export {
  containsJapaneseScript,
  containsKanji,
  detectScriptLanguageHint,
  kanaToRomaji,
  romanizeForCtc,
} from './romanize';

export {
  enrichLyricsTrackWithJapaneseRomaji,
  groupTokensIntoJapanesePhrases,
  loadJapaneseTokenizer,
  romanizeJapaneseText,
  type JapanesePhrase,
  type JapaneseTokenizer,
} from './japaneseRomaji';

export {
  MMS_FA_BLANK_ID,
  MMS_FA_EMISSION_VOCAB_SIZE,
  MMS_FA_STAR_ID,
  MMS_FA_VOCAB,
  alignPreparedLinesWithCtc,
  alignWordsWithCtc,
  computeVocalActivityMask,
  detectLyricsDrift,
  findFirstVocalOnsetSec,
  planAudioChunks,
  shouldApplyAutoDriftShift,
  stitchChunkLogProbs,
  viterbiCtcAlign,
  type AlignedCtcToken,
  type AutoDriftShiftGuardParams,
  type CtcChunkEmission,
  type CtcChunkSlice,
  type PreparedCtcLine,
  type PreparedCtcWord,
  type VocalActivityMaskResult,
} from './ctcAligner';

export {
  CTC_MODEL_CACHE_NAME,
  DEFAULT_CTC_MODEL_URL,
  alignLyricsTrackWithCtcModel,
  extractCleanLinesForCtc,
  isCtcModelCached,
  prepareLyricsLinesForCtc,
  type AlignLyricsWithCtcParams,
  type CtcAlignProgress,
} from './ctcOnnxClient';

export {
  autoSyncPlainLyricsToVocals,
  detectVocalSpans,
  parsePlainLyricLines,
  type VocalSpan,
} from './plainAutoSync';
