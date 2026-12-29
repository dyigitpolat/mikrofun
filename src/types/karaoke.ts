/**
 * Shared TypeScript contracts for the pure-browser Karaoke App.
 *
 * All four feature modules (`src/audio/`, `src/lyrics/`, `src/pitch/`, `src/ui/`)
 * import exclusively from this contract module to keep boundaries explicit and
 * strictly typed (`strict: true`, zero `any`).
 */

// ---------------------------------------------------------------------------
// 1. Song Metadata, File Import, Vocal Separation & Cache
// ---------------------------------------------------------------------------

/** Normalized track metadata used for UI display, OPFS cache keying, and lyrics lookup. */
export interface SongMetadata {
  /** Stable track key (content hash of the uploaded file, or a YouTube videoId for older saved songs). */
  readonly id: string;
  /** Cleaned song title (stripped of "[4K]", "(Official Video)", etc.). */
  readonly title: string;
  /** Cleaned primary artist name. */
  readonly artist: string;
  /** Optional album name when known. */
  readonly album?: string;
  /** Optional ISO-639-1 language code (e.g. "tr", "ko", "en", "de"). */
  readonly language?: string;
  /** Duration of the prepared audio in seconds. */
  readonly durationSec: number;
  /** Full length of the uploaded file, set only when the user stopped early and kept just the start. */
  readonly fullDurationSec?: number;
  /** MIME type of the uploaded video shown as the stage backdrop (absent for audio-only files). */
  readonly videoType?: string;
  /** YouTube video ID of an older saved song, for its IFrame backdrop and SponsorBlock lookup. */
  readonly youtubeVideoId?: string;
  /** Optional raw title (file name or YouTube title) prior to cleanup. */
  readonly rawTitle?: string;
  /** Optional YouTube channel name (used as artist fallback). */
  readonly channelName?: string;
  /** Optional album art or thumbnail URL (a data URL for uploaded files). */
  readonly thumbnailUrl?: string;
}

/** Available in-browser vocal separation backends/models. */
export type SeparationModelId =
  | 'dsp-midside'
  | 'scnet-webgpu'
  | 'mdx-karaoke-webgpu'
  | 'mdx-voc-ft-webgpu'
  | 'roformer-webgpu'
  | 'preseparated-demo';

/** Lifecycle phase while turning an uploaded file into a karaoke song. */
export type ImportStatus =
  | 'idle'
  | 'reading-file'
  | 'loading-model'
  | 'separating'
  | 'syncing'
  | 'error';

/** Lifecycle phase while downloading and compiling a vocal-separation model. */
export type ModelLoadPhase = 'downloading' | 'compiling' | 'ready';

/** Structured progress update emitted while loading/initializing a vocal-separation model. */
export interface ModelLoadProgress {
  readonly phase: ModelLoadPhase;
  /** Number of model bytes downloaded so far (0 for instant DSP fallback). */
  readonly loadedBytes: number;
  /** Total model size in bytes when known (e.g. from HTTP Content-Length). */
  readonly totalBytes?: number;
  /** Completion percentage in [0, 100] when determinable. */
  readonly percent?: number;
  /** Execution provider being initialized or ready. */
  readonly executionProvider?: 'webgpu' | 'wasm' | 'dsp';
  /** Human-readable status update suitable for HUD or status pill display. */
  readonly message: string;
}

/** Typed playback status for the on-stage video backdrop. */
export type VideoPlaybackStatus =
  | 'idle'
  | 'loading'
  | 'playing'
  | 'buffering'
  | 'paused'
  | 'ended'
  | 'ambient-fallback'
  | 'error';

/** One stereo PCM window of the song, cut for vocal separation. */
export interface AudioChunk {
  /** Monotonic zero-based chunk index. */
  readonly index: number;
  /** Start timestamp of this chunk in the song timeline (seconds). */
  readonly startSec: number;
  /** Duration of this chunk in seconds (typically 8-10 s). */
  readonly durationSec: number;
  /** Sample rate of `left` and `right` PCM arrays (typically 44100 or 48000 Hz). */
  readonly sampleRate: number;
  /** Left channel normalized float32 samples in [-1, 1]. */
  readonly left: Float32Array;
  /** Right channel normalized float32 samples in [-1, 1]. */
  readonly right: Float32Array;
}

/** Result of separating one `AudioChunk` into karaoke instrumental + isolated vocal stems. */
export interface SeparatedChunk {
  /** Matches `AudioChunk.index`. */
  readonly index: number;
  /** Start timestamp in the song timeline (seconds). */
  readonly startSec: number;
  /** Duration of the separated chunk in seconds. */
  readonly durationSec: number;
  /** Sample rate of stereo stems (44100 or 48000 Hz). */
  readonly sampleRate: number;
  /** Karaoke backing instrumental left channel. */
  readonly instrumentalLeft: Float32Array;
  /** Karaoke backing instrumental right channel. */
  readonly instrumentalRight: Float32Array;
  /** Isolated vocal stem left channel (for optional Guide Vocal blend). */
  readonly vocalLeft: Float32Array;
  /** Isolated vocal stem right channel. */
  readonly vocalRight: Float32Array;
  /** Downsampled 16 kHz mono vocal stem for fast SwiftF0 / VAD / alignment. */
  readonly vocalMono16k: Float32Array;
  /** Model that produced this chunk. */
  readonly modelId: SeparationModelId;
  /** What actually ran the model for this chunk (it can change if a GPU fails midway). */
  readonly provider?: 'webgpu' | 'wasm';
  /** Wall-clock inference time for this chunk in milliseconds. */
  readonly inferenceMs: number;
}

/** Metadata record for a song cached in browser OPFS for instant replay. */
export interface CachedSongEntry {
  /** Cache key (`songId` + model identifier). */
  readonly cacheKey: string;
  /** Song metadata stored alongside the stems. */
  readonly metadata: SongMetadata;
  /** Model used to generate the cached stems. */
  readonly modelId: SeparationModelId;
  /** Unix epoch timestamp (ms) when cached. */
  readonly cachedAtMs: number;
  /** Total OPFS byte footprint for audio stems + pitch/lyrics JSON. */
  readonly totalBytes: number;
  /** Duration of cached audio in seconds. */
  readonly durationSec: number;
  /** True if precomputed pitch bars are stored in the cache entry. */
  readonly hasPitchBars: boolean;
  /** True if synced lyrics are stored in the cache entry. */
  readonly hasLyrics: boolean;
}

// ---------------------------------------------------------------------------
// 2. Online Lyrics Lookup, Synced Timings & Vocal-Activity Drift Analysis
// ---------------------------------------------------------------------------

/** Single timed word inside a karaoke lyric line. */
export interface LyricWord {
  /** Display word in native script (Turkish, Korean Hangul, English, etc.). */
  readonly word: string;
  /** Word onset timestamp in seconds relative to song start. */
  readonly start: number;
  /** Word offset timestamp in seconds relative to song start. */
  readonly end: number;
  /** Optional alignment confidence in [0, 1]. */
  readonly confidence?: number;
  /** Optional romanized reading (e.g. Hangul -> Revised Romanization). */
  readonly romanized?: string;
}

/** Single synchronized lyric line with optional word-level timings. */
export interface LyricLine {
  /** Line start timestamp in seconds. */
  readonly start: number;
  /** Line end timestamp in seconds. */
  readonly end: number;
  /** Full display text of the line. */
  readonly text: string;
  /** Word-level karaoke timings when available (empty array for line-only LRC). */
  readonly words: readonly LyricWord[];
}

/** Provenance of the active lyrics track. */
export type LyricsSource = 'lrclib' | 'demo-prealigned' | 'user-pasted' | 'plain-fallback' | 'none';

/** Complete lyrics track rendered on the karaoke stage. */
export interface LyricsTrack {
  /** Origin of the lyrics data. */
  readonly source: LyricsSource;
  /** Optional upstream LRCLIB record ID. */
  readonly lrclibId?: number;
  /** Artist and title of that record, to notice lyrics that belong to another song. */
  readonly matchedArtist?: string;
  readonly matchedTitle?: string;
  /** True when the user picked or approved these lyrics, so they are never second-guessed. */
  readonly confirmedByUser?: boolean;
  /** True when `lines` contain valid karaoke timestamps. */
  readonly isSynced: boolean;
  /** True when at least one line carries word-level timestamps. */
  readonly hasWordSync: boolean;
  /** Global offset currently applied to timestamps in milliseconds (SponsorBlock + drift + user nudge). */
  readonly offsetMs: number;
  /** Ordered synchronized lyric lines. */
  readonly lines: readonly LyricLine[];
  /** Plain-text lyrics fallback when unsynced. */
  readonly plainLyrics: string;
}

/** Recommended alignment windowing strategy from vocal-activity cross-correlation. */
export type AlignmentMode = 'windowed_ctc' | 'shifted_windowed_ctc' | 'full_stem_ctc';

/** Output of cross-correlating vocal-stem RMS activity against LRC line intervals. */
export interface DriftAnalysis {
  /** Estimated global offset to ADD to LRC timestamps in milliseconds. */
  readonly estimatedOffsetMs: number;
  /** Normalized correlation at 0 ms shift in [-1, 1]. */
  readonly correlationAtZero: number;
  /** Peak correlation achieved at `estimatedOffsetMs` in [-1, 1]. */
  readonly correlationAtBest: number;
  /** `correlationAtBest - correlationAtZero`. */
  readonly correlationImprovement: number;
  /** Recommended downstream sync strategy. */
  readonly recommendedMode: AlignmentMode;
  /** Human-readable explanation for UI/debug diagnostics. */
  readonly reason: string;
}

/** Request payload for online lyrics + SponsorBlock intro offset lookup. */
export interface LookupRequest {
  /** Cleaned or explicit artist name. */
  readonly artist?: string;
  /** Cleaned or explicit track title. */
  readonly title?: string;
  /** Optional raw YouTube video title (will be parsed if artist/title omitted). */
  readonly youtubeTitle?: string;
  /** Optional YouTube channel name (used as artist fallback after stripping "- Topic"/"VEVO"). */
  readonly youtubeChannel?: string;
  /** Optional 11-char YouTube video ID for SponsorBlock `music_offtopic` intro offset lookup. */
  readonly youtubeVideoId?: string;
  /** Optional track duration in seconds (for LRCLIB `/api/get` ±2 s matching). */
  readonly durationSec?: number;
}

/** Honest confidence level of an online LRCLIB lyric match. */
export type LyricMatchConfidence = 'high' | 'ambiguous' | 'none';

/** Ranked LRCLIB match candidate presented in the Choose Lyrics picker. */
export interface LyricMatchCandidate {
  readonly id: number;
  readonly artistName: string;
  readonly trackName: string;
  readonly albumName?: string;
  readonly durationSec?: number;
  readonly isSynced: boolean;
  readonly previewLines: readonly string[];
  readonly score: number;
  readonly track: LyricsTrack;
}

/** Combined result returned by the online lyrics + SponsorBlock lookup module. */
export interface LookupResult {
  /** Resolved lyrics track (with SponsorBlock intro shift applied if detected). */
  readonly track: LyricsTrack;
  /** Strategy that succeeded (e.g. "lrclib_get_exact", "lrclib_v2_search", "not_found"). */
  readonly matchStrategy: string;
  /** Match confidence level (`high`, `ambiguous`, or `none`). */
  readonly confidence: LyricMatchConfidence;
  /** True when the service could not be reached for part of the search, so it is worth retrying. */
  readonly incomplete?: boolean;
  /** Up to 5 deduplicated, ranked lyric-bearing candidates (winner first). */
  readonly candidates: readonly LyricMatchCandidate[];
  /** Intro offset in milliseconds fetched from SponsorBlock `music_offtopic` (0 if none). */
  readonly sponsorBlockIntroOffsetMs: number;
  /** True if SponsorBlock reported mid-song non-music skits. */
  readonly hasMidSongSkits: boolean;
  /** Difference between requested duration and matched LRCLIB duration in seconds. */
  readonly durationDeltaSec?: number;
  /** Total network lookup latency in milliseconds. */
  readonly latencyMs: number;
  /** Non-fatal diagnostic notes. */
  readonly warnings: readonly string[];
}

// ---------------------------------------------------------------------------
// 3. Offline Melody Extraction, Live Mic Pitch Tracking & Scoring
// ---------------------------------------------------------------------------

/** Single offline vocal-stem pitch frame extracted from the reference vocal track. */
export interface PitchFrame {
  /** Frame center time in seconds. */
  readonly timeSec: number;
  /** Detected fundamental frequency in Hz (`0` when unvoiced). */
  readonly frequencyHz: number;
  /** Continuous MIDI note number (e.g. A4 = 69.0; `0` when unvoiced). */
  readonly midi: number;
  /** Voicing confidence in [0, 1]. */
  readonly confidence: number;
  /** Frame RMS amplitude in [0, 1]. */
  readonly rms: number;
  /** True when the frame passes voicing + silence gating. */
  readonly voiced: boolean;
}

/** SingStar/UltraStar-style quantized note bar rendered on the scrolling pitch canvas. */
export interface NoteBar {
  /** Unique index of the note bar within the song. */
  readonly id: number;
  /** Note onset timestamp in seconds. */
  readonly startSec: number;
  /** Note end timestamp in seconds. */
  readonly endSec: number;
  /** Quantized reference MIDI pitch (integer or nearest semitone). */
  readonly midi: number;
  /** Optional human-readable pitch name (e.g. "A4", "F#4"). */
  readonly noteName: string;
  /** True if tagged as spoken/rap (scored on rhythmic onset + RMS energy, pitch ignored). */
  readonly isRap: boolean;
  /** Optional continuous F0 contour samples inside this bar for vibrato/scoop ribbon overlay. */
  readonly contour?: readonly { readonly timeSec: number; readonly midi: number }[];
}

/** Real-time singer pitch sample emitted by the AudioWorklet MPM detector over MessagePort. */
export interface MicPitchSample {
  /** Capture timestamp in seconds mapped onto the song timeline (post latency compensation). */
  readonly songTimeSec: number;
  /** Detected singer fundamental frequency in Hz (`0` if unvoiced/silent). */
  readonly frequencyHz: number;
  /** Continuous MIDI note number (`0` if unvoiced). */
  readonly midi: number;
  /** McLeod Pitch Method clarity score in [0, 1]. */
  readonly clarity: number;
  /** Instantaneous microphone RMS energy in [0, 1]. */
  readonly rms: number;
  /** True when clarity & RMS pass gating thresholds. */
  readonly voiced: boolean;
}

/** Live microphone & latency calibration configuration. */
export interface MicConfig {
  /** Always `false` by default — browser NS kills sustained sung falsetto notes. */
  readonly noiseSuppression: boolean;
  /** Always `false` by default — AGC flattens dynamics and pumps room bleed. */
  readonly autoGainControl: boolean;
  /** `false` for wired headphones (best), `true` or `'all'` for loudspeaker fallback. */
  readonly echoCancellation: boolean;
  /** Optional specific audio input deviceId from `enumerateDevices()`. */
  readonly deviceId?: string;
  /** Manual user latency calibration offset in milliseconds (added to AudioContext latency). */
  readonly manualOffsetMs: number;
  /** Extra algorithmic latency in milliseconds when key transpose / DSP worklet is active. */
  readonly dspLatencyMs: number;
}

/** Configurable parameters governing live singing tolerance and scoring fairness. */
export interface ScoringConfig {
  /** Compare circular pitch-class distance `mod 12` so any vocal range sings comfortably. */
  readonly octaveInvariant: boolean;
  /** Semitone transpose applied to backing track & reference guide bars (`-6`..`+6`). */
  readonly transposeSemitones: number;
  /** Maximum error in semitones for 100% Perfect credit (default: `0.5`). */
  readonly perfectBandSt: number;
  /** Outer bound of cosine Good decay (100% -> 50%, default: `1.25`). */
  readonly goodBandSt: number;
  /** Outer bound of cosine OK decay (50% -> 0%, default: `2.0`). */
  readonly okBandSt: number;
  /** Grace period ignored at the start of each note bar for attack scoop (ms, default: `60`). */
  readonly attackGraceMs: number;
  /** Grace period ignored at the end of each note bar for release tail (ms, default: `50`). */
  readonly releaseGraceMs: number;
  /** Sliding timing forgiveness window around playhead (ms, default: `100`). */
  readonly timingWindowMs: number;
}

/** Discrete rating bucket for a live singing frame. */
export type ScoreGrade = 'perfect' | 'good' | 'ok' | 'miss' | 'rap-hit' | 'inactive';

/** Per-frame live scoring evaluation returned for UI cursor coloring & score accumulation. */
export interface FrameScoreResult {
  /** Active note bar being scored (`null` during instrumental breaks or grace windows). */
  readonly activeNoteId: number | null;
  /** Discrete visual grade for cursor glow and hit particles. */
  readonly grade: ScoreGrade;
  /** Instantaneous frame credit in [0, 1]. */
  readonly accuracy: number;
  /** Signed pitch error in semitones (after optional `mod 12` folding; `null` if unvoiced/rap). */
  readonly semitoneError: number | null;
  /** True when the frame falls inside a rap/spoken bar. */
  readonly isRap: boolean;
}

/** Aggregate live karaoke session score on a 10,000-point SingStar/UltraStar scale. */
export interface SessionScoreState {
  /** Total score normalized to `0..10000`. */
  readonly totalScore: number;
  /** Pitch accuracy sub-score (`0..8000`, 80% weight). */
  readonly pitchScore: number;
  /** Phrase completion / consistency bonus (`0..1000`, 10% weight). */
  readonly phraseBonus: number;
  /** Dynamics / vibrato prosody bonus (`0..1000`, 10% weight). */
  readonly prosodyBonus: number;
  /** Current consecutive Perfect/Good frame streak. */
  readonly streak: number;
  /** Longest streak achieved in the session. */
  readonly maxStreak: number;
  /** Count of evaluated frames by rating bucket. */
  readonly counts: {
    readonly perfect: number;
    readonly good: number;
    readonly ok: number;
    readonly miss: number;
  };
  /** Overall letter rank (`S`, `A`, `B`, `C`, `D`). */
  readonly rank: 'S' | 'A' | 'B' | 'C' | 'D';
}
