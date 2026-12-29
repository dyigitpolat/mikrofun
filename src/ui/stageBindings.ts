/**
 * Event wiring between `StageDomRefs` controls and `KaraokeAppController` actions.
 *
 * Isolates all DOM listener boilerplate so `appController.ts` stays focused on
 * audio/stage coordination.
 */

import type { PlaybackMonitorMode } from '../audio';
import { formatTime } from './formatters';
import type { StageDomRefs } from './stageView';

export interface StageControlActions {
  readonly onChooseSongFile: (file: File) => void;
  readonly onTogglePlayPause: () => void;
  readonly onJumpToVocals: () => void;
  readonly onScrubStart: () => void;
  readonly onScrubCommit: (timeSec: number) => void;
  readonly onGuideVocalChange: (levelRatio: number) => void;
  readonly onMonitorModeChange: (mode: PlaybackMonitorMode) => void;
  readonly onToggleMic: () => void;
  readonly onToggleSimulatedSinging: () => void;
  readonly onToggleMelody: () => void;
  readonly onToggleScore: () => void;
  readonly onToggleVideoBackground: () => void;
  readonly onToggleSpeakerMode: () => void;
  readonly onToggleAdvancedSeparation: () => void;
  readonly onAdvancedModelUrlChange: (url: string) => void;
  readonly onToggleAiPrecisionSync: () => void;
  readonly onResyncCurrentSongNow: () => void;
  readonly onToggleOctaveInvariant: () => void;
  readonly onToggleRomanization: () => void;
  readonly onScrimOpacityChange: (opacity: number) => void;
  readonly onNudgeMicLatencyMs: (deltaMs: number) => void;
  readonly onSetMicLatencyMs: (ms: number) => void;
  readonly onNudgeLyricOffsetMs: (deltaMs: number) => void;
  readonly onSetLyricOffsetMs: (ms: number) => void;
  readonly onMelodyClarityChange: (clarityMin: number) => void;
  readonly onOpenLyricsModal: () => void;
  readonly onOpenCacheModal: () => void;
  readonly onToggleSettings: () => void;
  readonly onReplayTutorial: () => void;
  readonly onMicPromptEnable: () => void;
  readonly onMicPromptDismiss: () => void;
  readonly onLyricsPromptChoose: () => void;
  readonly onLyricsPromptKeep: () => void;
  readonly onImportFinishEarly: () => void;
  readonly onImportCancel: () => void;
}

/** Attach all top-bar, settings popover, import-HUD, and bottom cinema dock event handlers. */
export function bindStageControls(refs: StageDomRefs, actions: StageControlActions): void {
  refs.songFileInput.addEventListener('change', () => {
    const file = refs.songFileInput.files?.[0];
    // Reset so choosing the same file again still fires `change`.
    refs.songFileInput.value = '';
    if (file) actions.onChooseSongFile(file);
  });
  bindFileDrop(refs.dropOverlay, actions.onChooseSongFile);

  refs.playPauseBtn.addEventListener('click', () => actions.onTogglePlayPause());
  refs.jumpVocalsBtn.addEventListener('click', () => actions.onJumpToVocals());

  refs.scrubSlider.addEventListener('pointerdown', () => actions.onScrubStart());
  refs.scrubSlider.addEventListener('input', () => {
    refs.currentTimeEl.textContent = formatTime(Number.parseFloat(refs.scrubSlider.value));
  });
  refs.scrubSlider.addEventListener('change', () => {
    actions.onScrubCommit(Number.parseFloat(refs.scrubSlider.value));
  });

  refs.guideVocalSlider.addEventListener('input', () => {
    const pct = Number.parseInt(refs.guideVocalSlider.value, 10) || 0;
    refs.guideVocalValueEl.textContent = `${pct}%`;
    actions.onGuideVocalChange(pct / 100);
  });

  refs.modeKaraokeBtn.addEventListener('click', () => actions.onMonitorModeChange('karaoke'));
  refs.modeOriginalBtn.addEventListener('click', () => actions.onMonitorModeChange('original'));
  refs.micToggleBtn.addEventListener('click', () => actions.onToggleMic());
  refs.simSingingBtn.addEventListener('click', () => actions.onToggleSimulatedSinging());
  refs.toggleMelodyBtn.addEventListener('click', () => actions.onToggleMelody());
  refs.toggleScoreBtn.addEventListener('click', () => actions.onToggleScore());
  refs.toggleVideoBgBtn.addEventListener('click', () => actions.onToggleVideoBackground());
  refs.speakerModeBtn.addEventListener('click', () => actions.onToggleSpeakerMode());
  refs.advancedSeparationBtn.addEventListener('click', () => actions.onToggleAdvancedSeparation());
  refs.advancedModelUrlInput.addEventListener('change', () =>
    actions.onAdvancedModelUrlChange(refs.advancedModelUrlInput.value.trim()),
  );
  refs.aiPrecisionSyncBtn.addEventListener('click', () => actions.onToggleAiPrecisionSync());
  refs.aiSyncCurrentBtn.addEventListener('click', () => actions.onResyncCurrentSongNow());
  refs.octaveBtn.addEventListener('click', () => actions.onToggleOctaveInvariant());
  refs.romanizationBtn.addEventListener('click', () => actions.onToggleRomanization());

  refs.scrimSlider.addEventListener('input', () => {
    const parsed = Number(refs.scrimSlider.value);
    const pct = Number.isFinite(parsed) ? parsed : 90;
    refs.scrimValueEl.textContent = `${pct}%`;
    actions.onScrimOpacityChange(pct / 100);
  });

  refs.micLatencyDecBtn.addEventListener('click', () => actions.onNudgeMicLatencyMs(-10));
  refs.micLatencyIncBtn.addEventListener('click', () => actions.onNudgeMicLatencyMs(10));
  refs.micLatencyResetBtn.addEventListener('click', () => actions.onSetMicLatencyMs(0));
  refs.micLatencySlider.addEventListener('input', () => {
    const val = Number(refs.micLatencySlider.value);
    if (Number.isFinite(val)) actions.onSetMicLatencyMs(val);
  });

  refs.lyricOffsetDecBtn.addEventListener('click', () => actions.onNudgeLyricOffsetMs(-100));
  refs.lyricOffsetIncBtn.addEventListener('click', () => actions.onNudgeLyricOffsetMs(100));
  refs.lyricOffsetResetBtn.addEventListener('click', () => actions.onSetLyricOffsetMs(0));
  refs.lyricOffsetSlider.addEventListener('input', () => {
    const val = Number(refs.lyricOffsetSlider.value);
    if (Number.isFinite(val)) actions.onSetLyricOffsetMs(val);
  });
  refs.melodyClaritySlider.addEventListener('input', () => {
    const val = Number(refs.melodyClaritySlider.value);
    if (!Number.isFinite(val)) return;
    refs.melodyClarityValueEl.textContent = val.toFixed(2);
    actions.onMelodyClarityChange(val);
  });

  refs.openLyricsBtn.addEventListener('click', () => actions.onOpenLyricsModal());
  refs.importStep2Btn.addEventListener('click', () => actions.onOpenLyricsModal());
  refs.openCacheBtn.addEventListener('click', () => actions.onOpenCacheModal());
  refs.settingsBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    actions.onToggleSettings();
  });
  refs.replayTutorialBtn.addEventListener('click', () => actions.onReplayTutorial());
  refs.micPromptEnableBtn.addEventListener('click', () => actions.onMicPromptEnable());
  refs.micPromptDismissBtn.addEventListener('click', () => actions.onMicPromptDismiss());
  refs.lyricsPromptChooseBtn.addEventListener('click', () => actions.onLyricsPromptChoose());
  refs.lyricsPromptKeepBtn.addEventListener('click', () => actions.onLyricsPromptKeep());
  refs.importSaveBtn.addEventListener('click', () => actions.onImportFinishEarly());
  refs.importCancelBtn.addEventListener('click', () => actions.onImportCancel());
}

/** Accept a file dropped anywhere on the page (which would otherwise navigate away to it). */
function bindFileDrop(overlay: HTMLElement, onFile: (file: File) => void): void {
  const carriesFile = (e: DragEvent): boolean => e.dataTransfer?.types.includes('Files') ?? false;
  const showOverlay = (visible: boolean): void => {
    overlay.classList.toggle('hidden', !visible);
    overlay.classList.toggle('flex', visible);
  };

  window.addEventListener('dragover', (e) => {
    if (!carriesFile(e)) return;
    e.preventDefault();
    showOverlay(true);
  });
  window.addEventListener('dragleave', (e) => {
    // `relatedTarget` is null only when the drag leaves the window itself.
    if (e.relatedTarget === null) showOverlay(false);
  });
  window.addEventListener('drop', (e) => {
    if (!carriesFile(e)) return;
    e.preventDefault();
    showOverlay(false);
    const file = e.dataTransfer?.files[0];
    if (file) onFile(file);
  });
}
