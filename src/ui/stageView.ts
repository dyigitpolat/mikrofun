/**
 * Strongly-typed DOM mount & stateless view-update helpers for the MikroFun Editorial Hug stage.
 */

import type { SessionScoreState } from '../types/karaoke';
import type { ImportSnapshot } from './importFlow';
import { formatSignedMs, rankBadgeClasses, requireElement } from './formatters';
import { buildFullStageMarkup } from './stageTemplate';
import {
  computeSessionAccuracyPercent,
  deriveImportHudViewModel,
  type LiveStatusPillState,
  type LiveStatusTone,
  type PitchCueState,
} from './statusFormatter';

const ACCURACY_RING_CIRCUMFERENCE = 138.23;

/** Strongly-typed handles to every interactive control and readout on the stage. */
export interface StageDomRefs {
  readonly songFileInput: HTMLInputElement;
  readonly songFileNameEl: HTMLElement;
  readonly dropOverlay: HTMLElement;
  readonly openLyricsBtn: HTMLButtonElement;
  readonly trackLyricsPillLabel: HTMLElement;
  readonly trackLyricsPillHover: HTMLElement;
  readonly openCacheBtn: HTMLButtonElement;
  readonly cacheCountBadge: HTMLElement;
  readonly settingsBtn: HTMLButtonElement;
  readonly settingsMenu: HTMLElement;

  readonly liveStatusPill: HTMLElement;
  readonly liveStatusSpinner: SVGSVGElement;
  readonly liveStatusDot: HTMLElement;
  readonly liveStatusText: HTMLElement;

  readonly videoBackdropLayer: HTMLElement;
  readonly videoBackdropMount: HTMLElement;
  readonly scrimLayer: HTMLElement;
  readonly ambientThumbnail: HTMLImageElement;

  readonly trackTitleEl: HTMLElement;
  readonly trackArtistEl: HTMLElement;
  readonly trackSourceBadge: HTMLElement;
  readonly jumpVocalsBtn: HTMLButtonElement;

  readonly scoreHud: HTMLElement;
  readonly scoreAccuracyRing: SVGCircleElement;
  readonly scoreAccuracyText: HTMLElement;
  readonly scoreTotalEl: HTMLElement;
  readonly scoreRankEl: HTMLElement;
  readonly scoreStreakEl: HTMLElement;
  readonly scoreBreakdownEl: HTMLElement;

  readonly micReadyPrompt: HTMLElement;
  readonly micPromptEnableBtn: HTMLButtonElement;
  readonly micPromptDismissBtn: HTMLButtonElement;
  readonly lyricsConfirmPrompt: HTMLElement;
  readonly lyricsConfirmMessageEl: HTMLElement;
  readonly lyricsPromptChooseBtn: HTMLButtonElement;
  readonly lyricsPromptKeepBtn: HTMLButtonElement;

  readonly importHud: HTMLElement;
  readonly importSpinner: SVGSVGElement;
  readonly importDot: HTMLElement;
  readonly importMessageEl: HTMLElement;
  readonly importStepEls: readonly HTMLElement[];
  readonly importStep2Btn: HTMLButtonElement;
  readonly importStep2Label: HTMLElement;
  readonly importProgressFill: HTMLElement;
  readonly importStatsEl: HTMLElement;
  readonly importSaveBtn: HTMLButtonElement;
  readonly importCancelBtn: HTMLButtonElement;

  readonly melodyPanel: HTMLElement;
  readonly pitchCanvas: HTMLCanvasElement;
  readonly pitchCueBadge: HTMLElement;
  readonly lyricsMount: HTMLElement;
  readonly toastContainer: HTMLElement;

  readonly playPauseBtn: HTMLButtonElement;
  readonly currentTimeEl: HTMLElement;
  readonly durationEl: HTMLElement;
  readonly scrubSlider: HTMLInputElement;
  readonly vocalEntryMarker: HTMLElement;

  readonly guideVocalSlider: HTMLInputElement;
  readonly guideVocalValueEl: HTMLElement;
  readonly modeKaraokeBtn: HTMLButtonElement;
  readonly modeOriginalBtn: HTMLButtonElement;

  readonly micToggleBtn: HTMLButtonElement;
  readonly micDotEl: HTMLElement;
  readonly micLabelEl: HTMLElement;
  readonly simSingingBtn: HTMLButtonElement;
  readonly toggleMelodyBtn: HTMLButtonElement;
  readonly toggleScoreBtn: HTMLButtonElement;
  readonly toggleVideoBgBtn: HTMLButtonElement;
  readonly speakerModeBtn: HTMLButtonElement;
  readonly advancedSeparationBtn: HTMLButtonElement;
  readonly advancedSeparationWarning: HTMLElement;
  readonly customModelGroup: HTMLElement;
  readonly advancedModelUrlInput: HTMLInputElement;
  readonly aiPrecisionSyncBtn: HTMLButtonElement;
  readonly aiPrecisionSyncWarning: HTMLElement;
  readonly aiSyncCurrentBtn: HTMLButtonElement;
  readonly octaveBtn: HTMLButtonElement;
  readonly romanizationBtn: HTMLButtonElement;

  readonly scrimSlider: HTMLInputElement;
  readonly scrimValueEl: HTMLElement;
  readonly micLatencyDecBtn: HTMLButtonElement;
  readonly micLatencyIncBtn: HTMLButtonElement;
  readonly micLatencySlider: HTMLInputElement;
  readonly micLatencyResetBtn: HTMLButtonElement;
  readonly micLatencyValueEl: HTMLElement;
  readonly lyricOffsetDecBtn: HTMLButtonElement;
  readonly lyricOffsetIncBtn: HTMLButtonElement;
  readonly lyricOffsetSlider: HTMLInputElement;
  readonly lyricOffsetResetBtn: HTMLButtonElement;
  readonly lyricOffsetValueEl: HTMLElement;
  readonly melodyClaritySlider: HTMLInputElement;
  readonly melodyClarityValueEl: HTMLElement;
  readonly replayTutorialBtn: HTMLButtonElement;
}

/** Mount the dark-cinema stage markup inside `root` and resolve typed element references. */
export function mountStageView(root: HTMLElement): StageDomRefs {
  root.innerHTML = buildFullStageMarkup();
  const importStep2Btn = requireElement<HTMLButtonElement>(root, '[data-testid="import-step-2"]');

  return {
    songFileInput: requireElement<HTMLInputElement>(root, '[data-testid="song-file-input"]'),
    songFileNameEl: requireElement<HTMLElement>(root, '[data-testid="song-file-name"]'),
    dropOverlay: requireElement<HTMLElement>(root, '[data-testid="drop-overlay"]'),
    openLyricsBtn: requireElement<HTMLButtonElement>(root, '[data-testid="open-lyrics-modal"]'),
    trackLyricsPillLabel: requireElement<HTMLElement>(root, '[data-testid="track-lyrics-pill-label"]'),
    trackLyricsPillHover: requireElement<HTMLElement>(root, '[data-testid="track-lyrics-pill-hover"]'),
    openCacheBtn: requireElement<HTMLButtonElement>(root, '[data-testid="open-cache-modal"]'),
    cacheCountBadge: requireElement<HTMLElement>(root, '[data-testid="cache-count-badge"]'),
    settingsBtn: requireElement<HTMLButtonElement>(root, '[data-testid="settings-btn"]'),
    settingsMenu: requireElement<HTMLElement>(root, '[data-testid="settings-menu"]'),

    liveStatusPill: requireElement<HTMLElement>(root, '[data-testid="live-status-pill"]'),
    liveStatusSpinner: requireElement<SVGSVGElement>(root, '[data-testid="live-status-spinner"]'),
    liveStatusDot: requireElement<HTMLElement>(root, '[data-testid="live-status-dot"]'),
    liveStatusText: requireElement<HTMLElement>(root, '[data-testid="live-status-text"]'),

    videoBackdropLayer: requireElement<HTMLElement>(root, '[data-testid="video-backdrop-layer"]'),
    videoBackdropMount: requireElement<HTMLElement>(root, '[data-testid="video-backdrop-mount"]'),
    scrimLayer: requireElement<HTMLElement>(root, '[data-testid="stage-scrim"]'),
    ambientThumbnail: requireElement<HTMLImageElement>(root, '[data-testid="ambient-thumbnail"]'),

    trackTitleEl: requireElement<HTMLElement>(root, '[data-testid="track-title"]'),
    trackArtistEl: requireElement<HTMLElement>(root, '[data-testid="track-artist"]'),
    trackSourceBadge: requireElement<HTMLElement>(root, '[data-testid="track-source-badge"]'),
    jumpVocalsBtn: requireElement<HTMLButtonElement>(root, '[data-testid="jump-vocals-btn"]'),

    scoreHud: requireElement<HTMLElement>(root, '[data-testid="score-hud"]'),
    scoreAccuracyRing: requireElement<SVGCircleElement>(root, '[data-testid="score-accuracy-ring"]'),
    scoreAccuracyText: requireElement<HTMLElement>(root, '[data-testid="score-accuracy-text"]'),
    scoreTotalEl: requireElement<HTMLElement>(root, '[data-testid="score-total"]'),
    scoreRankEl: requireElement<HTMLElement>(root, '[data-testid="score-rank"]'),
    scoreStreakEl: requireElement<HTMLElement>(root, '[data-testid="score-streak"]'),
    scoreBreakdownEl: requireElement<HTMLElement>(root, '[data-testid="score-breakdown"]'),

    micReadyPrompt: requireElement<HTMLElement>(root, '[data-testid="mic-ready-prompt"]'),
    micPromptEnableBtn: requireElement<HTMLButtonElement>(root, '[data-testid="mic-prompt-enable"]'),
    micPromptDismissBtn: requireElement<HTMLButtonElement>(root, '[data-testid="mic-prompt-dismiss"]'),
    lyricsConfirmPrompt: requireElement<HTMLElement>(root, '[data-testid="lyrics-confirm-prompt"]'),
    lyricsConfirmMessageEl: requireElement<HTMLElement>(root, '[data-testid="lyrics-confirm-message"]'),
    lyricsPromptChooseBtn: requireElement<HTMLButtonElement>(root, '[data-testid="lyrics-prompt-choose"]'),
    lyricsPromptKeepBtn: requireElement<HTMLButtonElement>(root, '[data-testid="lyrics-prompt-keep"]'),

    importHud: requireElement<HTMLElement>(root, '[data-testid="import-hud"]'),
    importSpinner: requireElement<SVGSVGElement>(root, '[data-testid="import-spinner"]'),
    importDot: requireElement<HTMLElement>(root, '[data-testid="import-dot"]'),
    importMessageEl: requireElement<HTMLElement>(root, '[data-testid="import-message"]'),
    importStepEls: [
      requireElement<HTMLElement>(root, '[data-testid="import-step-1"]'),
      importStep2Btn,
      requireElement<HTMLElement>(root, '[data-testid="import-step-3"]'),
      requireElement<HTMLElement>(root, '[data-testid="import-step-4"]'),
      requireElement<HTMLElement>(root, '[data-testid="import-step-5"]'),
    ],
    importStep2Btn,
    importStep2Label: requireElement<HTMLElement>(root, '[data-testid="import-step-2-label"]'),
    importProgressFill: requireElement<HTMLElement>(root, '[data-testid="import-progress-fill"]'),
    importStatsEl: requireElement<HTMLElement>(root, '[data-testid="import-stats"]'),
    importSaveBtn: requireElement<HTMLButtonElement>(root, '[data-testid="import-save-btn"]'),
    importCancelBtn: requireElement<HTMLButtonElement>(root, '[data-testid="import-cancel-btn"]'),

    melodyPanel: requireElement<HTMLElement>(root, '[data-testid="melody-panel"]'),
    pitchCanvas: requireElement<HTMLCanvasElement>(root, '[data-testid="pitch-canvas"]'),
    pitchCueBadge: requireElement<HTMLElement>(root, '[data-testid="pitch-cue-badge"]'),
    lyricsMount: requireElement<HTMLElement>(root, '[data-testid="lyrics-overlay"]'),
    toastContainer: requireElement<HTMLElement>(root, '[data-testid="toast-container"]'),

    playPauseBtn: requireElement<HTMLButtonElement>(root, '[data-testid="play-pause-btn"]'),
    currentTimeEl: requireElement<HTMLElement>(root, '[data-testid="current-time"]'),
    durationEl: requireElement<HTMLElement>(root, '[data-testid="duration-time"]'),
    scrubSlider: requireElement<HTMLInputElement>(root, '[data-testid="scrub-slider"]'),
    vocalEntryMarker: requireElement<HTMLElement>(root, '[data-testid="vocal-entry-marker"]'),

    guideVocalSlider: requireElement<HTMLInputElement>(root, '[data-testid="guide-vocal-slider"]'),
    guideVocalValueEl: requireElement<HTMLElement>(root, '[data-testid="guide-vocal-value"]'),
    modeKaraokeBtn: requireElement<HTMLButtonElement>(root, '[data-testid="mode-karaoke-btn"]'),
    modeOriginalBtn: requireElement<HTMLButtonElement>(root, '[data-testid="mode-original-btn"]'),

    micToggleBtn: requireElement<HTMLButtonElement>(root, '[data-testid="mic-toggle-btn"]'),
    micDotEl: requireElement<HTMLElement>(root, '[data-testid="mic-dot"]'),
    micLabelEl: requireElement<HTMLElement>(root, '[data-testid="mic-label"]'),
    simSingingBtn: requireElement<HTMLButtonElement>(root, '[data-testid="simulate-singing-btn"]'),
    toggleMelodyBtn: requireElement<HTMLButtonElement>(root, '[data-testid="toggle-melody-btn"]'),
    toggleScoreBtn: requireElement<HTMLButtonElement>(root, '[data-testid="toggle-score-btn"]'),
    toggleVideoBgBtn: requireElement<HTMLButtonElement>(root, '[data-testid="toggle-video-bg-btn"]'),
    speakerModeBtn: requireElement<HTMLButtonElement>(root, '[data-testid="speaker-mode-btn"]'),
    advancedSeparationBtn: requireElement<HTMLButtonElement>(root, '[data-testid="advanced-separation-btn"]'),
    advancedSeparationWarning: requireElement<HTMLElement>(root, '[data-testid="advanced-separation-warning"]'),
    customModelGroup: requireElement<HTMLElement>(root, '[data-testid="custom-model-group"]'),
    advancedModelUrlInput: requireElement<HTMLInputElement>(root, '[data-testid="advanced-model-url-input"]'),
    aiPrecisionSyncBtn: requireElement<HTMLButtonElement>(root, '[data-testid="ai-precision-sync-btn"]'),
    aiPrecisionSyncWarning: requireElement<HTMLElement>(root, '[data-testid="ai-precision-sync-warning"]'),
    aiSyncCurrentBtn: requireElement<HTMLButtonElement>(root, '[data-testid="ai-sync-current-btn"]'),
    octaveBtn: requireElement<HTMLButtonElement>(root, '[data-testid="octave-invariant-btn"]'),
    romanizationBtn: requireElement<HTMLButtonElement>(root, '[data-testid="romanization-btn"]'),

    scrimSlider: requireElement<HTMLInputElement>(root, '[data-testid="scrim-slider"]'),
    scrimValueEl: requireElement<HTMLElement>(root, '[data-testid="scrim-value"]'),
    micLatencyDecBtn: requireElement<HTMLButtonElement>(root, '[data-testid="mic-latency-dec"]'),
    micLatencyIncBtn: requireElement<HTMLButtonElement>(root, '[data-testid="mic-latency-inc"]'),
    micLatencySlider: requireElement<HTMLInputElement>(root, '[data-testid="mic-latency-slider"]'),
    micLatencyResetBtn: requireElement<HTMLButtonElement>(root, '[data-testid="mic-latency-reset"]'),
    micLatencyValueEl: requireElement<HTMLElement>(root, '[data-testid="mic-latency-value"]'),
    lyricOffsetDecBtn: requireElement<HTMLButtonElement>(root, '[data-testid="lyric-offset-dec"]'),
    lyricOffsetIncBtn: requireElement<HTMLButtonElement>(root, '[data-testid="lyric-offset-inc"]'),
    lyricOffsetSlider: requireElement<HTMLInputElement>(root, '[data-testid="lyric-offset-slider"]'),
    lyricOffsetResetBtn: requireElement<HTMLButtonElement>(root, '[data-testid="lyric-offset-reset"]'),
    lyricOffsetValueEl: requireElement<HTMLElement>(root, '[data-testid="lyric-offset-value"]'),
    melodyClaritySlider: requireElement<HTMLInputElement>(root, '[data-testid="melody-clarity-slider"]'),
    melodyClarityValueEl: requireElement<HTMLElement>(root, '[data-testid="melody-clarity-value"]'),
    replayTutorialBtn: requireElement<HTMLButtonElement>(root, '[data-testid="replay-tutorial-btn"]'),
  };
}

/** Update the Track Card's clickable Lyrics pill (`Lyrics`, `Lyrics ✓`, or amber `Check Lyrics?`). */
export function updateTrackLyricsPill(
  refs: StageDomRefs,
  hasLyrics: boolean,
  needsReview = false,
): void {
  if (needsReview) {
    refs.trackLyricsPillLabel.textContent = 'Check Lyrics?';
    refs.trackLyricsPillHover.textContent = 'Choose / Provide Lyrics';
    refs.openLyricsBtn.className =
      'group inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full border border-amber-400/50 bg-amber-500/20 hover:bg-amber-500/35 hover:border-amber-300/80 text-xs font-semibold text-amber-100 hover:text-white transition cursor-pointer';
    return;
  }
  refs.trackLyricsPillLabel.textContent = hasLyrics ? 'Lyrics ✓' : 'Lyrics';
  refs.trackLyricsPillHover.textContent = 'Provide Lyrics';
  refs.openLyricsBtn.className = hasLyrics
    ? 'group inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full border border-emerald-400/40 bg-emerald-500/15 hover:bg-violet-500/30 hover:border-violet-300/70 text-xs font-semibold text-emerald-200 hover:text-white transition cursor-pointer'
    : 'group inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full border border-white/15 bg-white/8 hover:bg-violet-500/30 hover:border-violet-300/70 text-xs font-semibold text-zinc-200 hover:text-white transition cursor-pointer';
}

/** Show or hide the gentle 1-tap microphone prompt banner using mutually exclusive Tailwind classes. */
export function setMicReadyPromptVisible(refs: StageDomRefs, visible: boolean): void {
  refs.micReadyPrompt.classList.toggle('hidden', !visible);
  refs.micReadyPrompt.classList.toggle('flex', visible);
}

const DEFAULT_LYRICS_CONFIRM_MESSAGE =
  'Not sure about these lyrics — pick a match or paste your own?';

/** Show or hide the non-blocking ambiguous-lyrics confirmation banner with optional custom reason. */
export function setLyricsConfirmPromptVisible(
  refs: StageDomRefs,
  visible: boolean,
  message?: string | null,
): void {
  if (visible) {
    refs.lyricsConfirmMessageEl.textContent =
      message && message.trim() ? message : DEFAULT_LYRICS_CONFIRM_MESSAGE;
  }
  refs.lyricsConfirmPrompt.classList.toggle('hidden', !visible);
  refs.lyricsConfirmPrompt.classList.toggle('flex', visible);
}

/** Update the top-right Live Score (0-10,000), Circular SVG Accuracy Ring, Streak & S/A/B/C/D Rank HUD. */
export function updateScoreHud(refs: StageDomRefs, score: SessionScoreState): void {
  refs.scoreTotalEl.textContent = score.totalScore.toLocaleString('en-US');
  refs.scoreRankEl.textContent = score.rank;
  refs.scoreRankEl.className = `w-9 h-9 rounded-xl flex items-center justify-center text-base font-black shadow-lg shrink-0 ${rankBadgeClasses(score.rank)}`;
  refs.scoreStreakEl.textContent = `${score.streak}`;
  refs.scoreBreakdownEl.textContent = `P ${score.counts.perfect} · G ${score.counts.good} · OK ${score.counts.ok}`;

  const accuracyPct = computeSessionAccuracyPercent(score);
  if (accuracyPct === null) {
    refs.scoreAccuracyText.textContent = '—';
    refs.scoreAccuracyRing.setAttribute('stroke-dashoffset', ACCURACY_RING_CIRCUMFERENCE.toFixed(2));
    refs.scoreAccuracyRing.setAttribute('stroke', '#94a3b8');
    return;
  }

  const offset = ACCURACY_RING_CIRCUMFERENCE * (1 - accuracyPct / 100);
  const strokeColor =
    accuracyPct >= 88 ? '#34d399' : accuracyPct >= 72 ? '#38bdf8' : accuracyPct >= 52 ? '#fbbf24' : '#f87171';
  refs.scoreAccuracyText.textContent = `${accuracyPct}%`;
  refs.scoreAccuracyRing.setAttribute('stroke-dashoffset', offset.toFixed(2));
  refs.scoreAccuracyRing.setAttribute('stroke', strokeColor);
}

/** Update the always-visible compact Live Status Pill in the header bar. */
export function updateLiveStatusPill(refs: StageDomRefs, state: LiveStatusPillState): void {
  const toneStyles = pillToneClasses(state.tone);
  refs.liveStatusPill.className = `inline-flex items-center gap-2 px-3 py-1.5 rounded-full border text-xs font-semibold max-w-full min-w-0 transition-colors duration-200 ${toneStyles.pill}`;
  if (state.spinning) {
    refs.liveStatusSpinner.setAttribute('class', `w-3.5 h-3.5 animate-spin shrink-0 ${toneStyles.spinner}`);
    refs.liveStatusDot.className = 'hidden';
  } else {
    refs.liveStatusSpinner.setAttribute('class', 'hidden');
    refs.liveStatusDot.className = `w-2 h-2 rounded-full shrink-0 ${toneStyles.dot} ${state.pulse ? 'animate-pulse' : ''}`;
  }
  refs.liveStatusText.textContent = state.label;
}

const PLAY_ICON_SVG =
  '<svg class="w-4 h-4 translate-x-[1px] shrink-0" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5.14v13.72a1 1 0 0 0 1.52.85l11.02-6.86a1 1 0 0 0 0-1.7L9.52 4.29A1 1 0 0 0 8 5.14Z" /></svg>';
const PAUSE_ICON_SVG =
  '<svg class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="4" width="4" height="16" rx="1.2" /><rect x="14" y="4" width="4" height="16" rx="1.2" /></svg>';

/** Update the dock Play/Pause CTA with crisp inline SVG icons and a luminous ready-to-play pill. */
export function updatePlayPauseButton(
  refs: StageDomRefs,
  state: 'idle' | 'ready' | 'playing',
): void {
  const btn = refs.playPauseBtn;
  btn.dataset['playState'] = state;
  if (state === 'ready') {
    btn.className =
      'px-5 h-11 rounded-full bg-gradient-to-r from-emerald-400 to-teal-300 hover:from-emerald-300 hover:to-teal-200 text-zinc-950 font-bold text-sm shadow-lg shadow-emerald-500/35 play-ready-pulse inline-flex items-center justify-center gap-2 transition cursor-pointer shrink-0';
    btn.innerHTML = `${PLAY_ICON_SVG}<span>Play</span>`;
    btn.setAttribute('aria-label', 'Play karaoke');
    return;
  }
  if (state === 'playing') {
    btn.className =
      'px-4 h-11 rounded-full bg-white hover:bg-violet-100 text-zinc-950 font-semibold text-sm shadow-lg inline-flex items-center justify-center transition cursor-pointer shrink-0';
    btn.innerHTML = PAUSE_ICON_SVG;
    btn.setAttribute('aria-label', 'Pause karaoke');
    return;
  }
  btn.className =
    'w-11 h-11 rounded-full bg-white/15 hover:bg-white/25 text-zinc-300 border border-white/15 inline-flex items-center justify-center transition cursor-pointer shrink-0';
  btn.innerHTML = PLAY_ICON_SVG;
  btn.setAttribute('aria-label', 'Play or pause karaoke');
}

/** Update the floating pitch cue badge over the Aurora Melody Horizon (hidden when idle/Listening). */
export function updatePitchCueBadge(refs: StageDomRefs, cue: PitchCueState): void {
  const isActive = cue.label !== 'Listening';
  const toneStyles = pillToneClasses(cue.tone);
  refs.pitchCueBadge.className = `absolute top-1.5 right-4 z-10 pointer-events-none transition-opacity duration-300 inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full border text-xs font-semibold tabular-nums ${
    isActive ? 'opacity-100' : 'opacity-0'
  } ${toneStyles.pill}`;
  refs.pitchCueBadge.textContent = cue.label;
}

/** Update the 5-step import & model-loading HUD banner. */
export function updateImportHud(refs: StageDomRefs, snap: ImportSnapshot): void {
  const vm = deriveImportHudViewModel(snap);
  if (!vm.visible) {
    refs.importHud.classList.add('hidden');
    return;
  }

  refs.importHud.classList.remove('hidden');
  refs.importMessageEl.textContent = vm.message;
  refs.importStatsEl.textContent = vm.statsText;

  const toneStyles = pillToneClasses(vm.indicatorTone);
  if (vm.spinning) {
    refs.importSpinner.setAttribute('class', `w-4 h-4 animate-spin shrink-0 ${toneStyles.spinner}`);
    refs.importDot.className = 'hidden';
  } else {
    refs.importSpinner.setAttribute('class', 'hidden');
    refs.importDot.className = `w-2.5 h-2.5 rounded-full shrink-0 ${toneStyles.dot} ${vm.indicatorPulse ? 'animate-pulse' : ''}`;
  }

  refs.importProgressFill.style.width = `${vm.progressPercent}%`;
  refs.importProgressFill.className = vm.indeterminate
    ? 'h-full rounded-full progress-indeterminate transition-all duration-200'
    : vm.indicatorTone === 'rose'
      ? 'h-full rounded-full bg-rose-500 transition-all duration-200'
      : 'h-full rounded-full bg-gradient-to-r from-violet-500 via-fuchsia-400 to-sky-400 transition-all duration-200';

  for (let i = 0; i < vm.steps.length; i++) {
    const stepVm = vm.steps[i];
    const stepEl = refs.importStepEls[i];
    if (!stepVm || !stepEl) continue;

    stepEl.dataset['stepState'] = stepVm.state;
    const labelText = stepVm.state === 'done' ? `✓ ${stepVm.label}` : stepVm.label;

    if (stepVm.step === 2) {
      // Preserve the hover-swap span ("Provide Lyrics") inside the interactive 2. Lyrics button
      refs.importStep2Label.textContent = labelText;
      const interactiveBase =
        'group px-2.5 py-0.5 rounded-full border transition cursor-pointer hover:border-violet-300/80 hover:bg-violet-500/35 hover:text-white';
      if (stepVm.state === 'done') {
        stepEl.className = `${interactiveBase} border-emerald-400/40 bg-emerald-500/15 text-emerald-200 font-semibold`;
      } else if (stepVm.state === 'active') {
        stepEl.className = `${interactiveBase} border-violet-400/65 bg-violet-500/25 text-white font-bold`;
      } else {
        stepEl.className = `${interactiveBase} border-white/10 bg-white/5 text-zinc-400 font-medium`;
      }
      continue;
    }

    stepEl.textContent = labelText;
    if (stepVm.state === 'done') {
      stepEl.className =
        'px-2.5 py-0.5 rounded-full border border-emerald-400/40 bg-emerald-500/15 text-emerald-200 font-semibold';
    } else if (stepVm.state === 'active') {
      stepEl.className =
        stepVm.step === 1
          ? 'px-2.5 py-0.5 rounded-full border border-amber-400/60 bg-amber-500/25 text-amber-100 font-bold'
          : 'px-2.5 py-0.5 rounded-full border border-violet-400/65 bg-violet-500/25 text-white font-bold';
    } else {
      stepEl.className =
        'px-2.5 py-0.5 rounded-full border border-white/10 bg-white/5 text-zinc-400 font-medium';
    }
  }

  refs.importSaveBtn.classList.toggle('hidden', !vm.showStopAndSing);
  refs.importSaveBtn.disabled = !vm.canStopAndSing;
  refs.importSaveBtn.setAttribute('aria-disabled', vm.canStopAndSing ? 'false' : 'true');
  refs.importSaveBtn.title = vm.canStopAndSing
    ? 'Stop here and sing the part that is ready'
    : 'Available once some of the song is ready';
}

/** Apply active/idle visual styling and ARIA pressed state to a studio pill toggle. */
export function setTogglePillState(button: HTMLButtonElement, active: boolean, activeTone = 'violet'): void {
  button.setAttribute('aria-pressed', active ? 'true' : 'false');
  const activeStyle =
    activeTone === 'emerald'
      ? 'bg-emerald-500/25 border-emerald-400/60 text-emerald-100'
      : activeTone === 'sky'
        ? 'bg-sky-500/25 border-sky-400/60 text-sky-100'
        : activeTone === 'amber'
          ? 'bg-amber-500/25 border-amber-400/60 text-amber-100'
          : 'bg-violet-500/25 border-violet-400/60 text-violet-100';
  const idleStyle = 'bg-zinc-900/80 border-white/10 text-zinc-300 hover:border-white/25 hover:text-white';
  button.className = `inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium transition cursor-pointer ${
    active ? activeStyle : idleStyle
  }`;
}

/** Display a non-blocking stage toast (Bluetooth warnings, OPFS confirmations, errors). */
export function showStageToast(
  container: HTMLElement,
  message: string,
  tone: 'info' | 'warning' | 'error' | 'success' = 'info',
): void {
  const toneClasses =
    tone === 'error'
      ? 'bg-rose-950/90 border-rose-500/50 text-rose-100'
      : tone === 'warning'
        ? 'bg-amber-950/90 border-amber-400/50 text-amber-100'
        : tone === 'success'
          ? 'bg-emerald-950/90 border-emerald-400/50 text-emerald-100'
          : 'bg-zinc-900/95 border-white/15 text-zinc-100';

  const toast = document.createElement('div');
  toast.dataset['testid'] = 'stage-toast';
  toast.className = `pointer-events-auto max-w-md px-3.5 py-2.5 rounded-xl border text-xs font-medium shadow-xl backdrop-blur-md transition-opacity duration-300 ${toneClasses}`;
  toast.textContent = message;
  container.appendChild(toast);

  window.setTimeout(() => {
    toast.style.opacity = '0';
    window.setTimeout(() => toast.remove(), 320);
  }, tone === 'warning' || tone === 'error' ? 6500 : 3800);
}

/** Format and display a signed millisecond nudge readout. */
export function setSignedMsText(el: HTMLElement, ms: number): void {
  el.textContent = formatSignedMs(ms);
}

/** Format a millisecond lyric offset as human-friendly signed seconds (`0.0 s`, `-1.5 s`, `+2.4 s`). */
export function formatSignedSecText(ms: number): string {
  const safeMs = Number.isFinite(ms) ? Math.round(ms) : 0;
  const tenths = Math.round(safeMs / 100);
  if (tenths === 0) return '0.0 s';
  const sign = tenths > 0 ? '+' : '-';
  return `${sign}${(Math.abs(tenths) / 10).toFixed(1)} s`;
}

/** Format and display a signed seconds readout. */
export function setSignedSecText(el: HTMLElement, ms: number): void {
  el.textContent = formatSignedSecText(ms);
}

function pillToneClasses(tone: LiveStatusTone): {
  readonly pill: string;
  readonly dot: string;
  readonly spinner: string;
} {
  switch (tone) {
    case 'emerald':
      return {
        pill: 'bg-emerald-500/15 border-emerald-400/40 text-emerald-100',
        dot: 'bg-emerald-400',
        spinner: 'text-emerald-300',
      };
    case 'amber':
      return {
        pill: 'bg-amber-500/15 border-amber-400/45 text-amber-100',
        dot: 'bg-amber-400',
        spinner: 'text-amber-300',
      };
    case 'violet':
      return {
        pill: 'bg-violet-500/15 border-violet-400/45 text-violet-100',
        dot: 'bg-violet-400',
        spinner: 'text-violet-300',
      };
    case 'sky':
      return {
        pill: 'bg-sky-500/15 border-sky-400/45 text-sky-100',
        dot: 'bg-sky-400',
        spinner: 'text-sky-300',
      };
    case 'rose':
      return {
        pill: 'bg-rose-500/15 border-rose-400/45 text-rose-100',
        dot: 'bg-rose-400',
        spinner: 'text-rose-300',
      };
    case 'zinc':
      return {
        pill: 'bg-zinc-900/90 border-white/15 text-zinc-300',
        dot: 'bg-zinc-400',
        spinner: 'text-zinc-300',
      };
  }
}
