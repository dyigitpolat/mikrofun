/**
 * Barrel export for the `src/pitch/` module:
 * - McLeod Pitch Method (MPM) detector & MIDI/Hz math
 * - Live microphone AudioWorklet tracker with Bluetooth detection & latency compensation
 * - Offline vocal-stem melody/prosody extraction, note quantization & automatic rap tagging
 * - Forgiving 10,000-point SingStar/UltraStar karaoke scoring engine
 */

export {
  DEFAULT_MAX_SINGING_HZ,
  DEFAULT_MIN_SINGING_HZ,
  DEFAULT_MPM_MIN_RMS,
  MedianPitchSmoother,
  clarityThresholdForHz,
  detectPitchMpm,
  hzToMidi,
  midiToHz,
  midiToNoteName,
  type MpmPitchResult,
} from './mpm';

export {
  DEFAULT_MIC_CONFIG,
  LiveMicTracker,
  WORKLET_ANALYSIS_LATENCY_SEC,
  computeTotalLatencySec,
  readDeviceLatency,
  detectBluetoothMicWarning,
  type LiveMicTrackerOptions,
} from './micTracker';

export {
  DEFAULT_OFFLINE_CLARITY_MIN,
  extractMelodyFromVocalStem,
  extractMelodyWithBackend,
  filterBarsToLyricWindows,
  quantizeFramesToBars,
  type ActiveTimeInterval,
  type MelodyExtractionOptions,
  type MelodyExtractionResult,
  type NeuralPitchBackend,
} from './melodyExtractor';

export {
  DEFAULT_SCORING_CONFIG,
  KaraokeScoringEngine,
  circularSemitoneDistance,
  detectVibrato,
  rankForTotalScore,
  scoreSemitoneError,
  signedSemitoneError,
} from './scoring';
