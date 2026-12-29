/**
 * Apple Music Sing–style Editorial Hug synchronized lyrics overlay controller.
 *
 * Features:
 * - Persistent DOM line and word nodes (never calls `innerHTML` during playback;
 *   rebuilds only when the track or romanization toggle changes).
 * - Multi-line left-aligned vertical scrolling stage gliding smoothly via CSS `transform`
 *   (1 softly faded past line above, large warm-ivory active line in focus, 2 softly
 *   blurred upcoming lines below).
 * - 60 fps progressive left-to-right word fill sweep (`--fill: 0%..100%` CSS gradient
 *   clip + gentle vertical lift and warm glow inside held syllables).
 * - 3 pulsing music dots (`• • •`) with a subtle countdown inside
 *   `[data-testid="instrumental-break-badge"]` during `>= 3.0 s` intro/interlude gaps.
 * - Optional crisp **Show Romanization** subtitle row directly underneath the active line.
 */

import { applyOffsetToTrack, interpolateLineWords, romanizeForCtc } from '../lyrics';
import type { LyricLine, LyricWord, LyricsTrack } from '../types/karaoke';
import { escapeHtml } from './formatters';

const BREAK_MIN_GAP_SEC = 3.0;
const LINE_ANTICIPATION_SEC = 0.28;
const USER_SCROLL_PAUSE_MS = 3500;

/** Visual hierarchy slot for each line inside the Apple Music Sing vertical viewport. */
export type LineVisualState = 'far' | 'past' | 'active' | 'next' | 'upcoming' | 'distant';

/** Resolved timeline snapshot for the multi-line scrolling lyrics stage. */
export interface ActiveLyricSnapshot {
  readonly currentLineIndex: number;
  readonly focusLineIndex: number;
  readonly nextLineIndex: number;
  readonly breakCountdownSec: number | null;
  readonly breakProgress: number;
}

interface WordDomNode {
  readonly span: HTMLSpanElement;
  readonly romSpan: HTMLSpanElement | null;
  lastState: 'upcoming' | 'active' | 'past';
  lastFillBucket: number;
}

interface LineDomNode {
  readonly lineEl: HTMLDivElement;
  readonly wordsEl: HTMLDivElement;
  readonly romanizedEl: HTMLDivElement | null;
  readonly wordNodes: readonly WordDomNode[];
  words: readonly LyricWord[];
  startSec: number;
  lastVisualState: LineVisualState;
}

/**
 * Compute the smooth left-to-right progressive fill percentage (`0..100`) for one word
 * at the given Web Audio `songTimeSec`.
 */
export function computeWordFillPercent(word: LyricWord, songTimeSec: number): number {
  if (!Number.isFinite(songTimeSec) || songTimeSec <= word.start) {
    return 0;
  }
  if (songTimeSec >= word.end) {
    return 100;
  }
  const duration = Math.max(0.02, word.end - word.start);
  const raw = ((songTimeSec - word.start) / duration) * 100;
  return Math.max(0, Math.min(100, Math.round(raw * 10) / 10));
}

/**
 * Classify a line's visual hierarchy slot relative to the current active and scroll-focus lines.
 */
export function classifyLineVisualState(
  lineIndex: number,
  activeLineIndex: number,
  focusLineIndex: number,
): LineVisualState {
  const delta = lineIndex - focusLineIndex;
  if (delta < -1) return 'far';
  if (delta === -1) return 'past';
  if (delta === 0) return activeLineIndex === lineIndex ? 'active' : 'next';
  if (delta === 1) return activeLineIndex >= 0 ? 'next' : 'upcoming';
  if (delta === 2) return activeLineIndex >= 0 ? 'upcoming' : 'distant';
  if (delta === 3) return activeLineIndex >= 0 ? 'distant' : 'far';
  return 'far';
}

/**
 * Resolve the active line, scroll focus anchor, upcoming line, and instrumental break
 * countdown for a synced `LyricLine[]` track at `songTimeSec`.
 */
export function resolveLyricsWindowState(lines: readonly LyricLine[], t: number): ActiveLyricSnapshot {
  const first = lines[0];
  if (!first) {
    return {
      currentLineIndex: -1,
      focusLineIndex: 0,
      nextLineIndex: -1,
      breakCountdownSec: null,
      breakProgress: 0,
    };
  }

  // Intro instrumental break before first vocal entry.
  if (t < first.start - LINE_ANTICIPATION_SEC) {
    const remaining = first.start - t;
    const isBreak = first.start >= BREAK_MIN_GAP_SEC;
    return {
      currentLineIndex: isBreak ? -1 : 0,
      focusLineIndex: 0,
      nextLineIndex: isBreak ? 0 : lines.length > 1 ? 1 : -1,
      breakCountdownSec: isBreak ? remaining : null,
      breakProgress: isBreak ? Math.max(0, Math.min(1, t / Math.max(0.1, first.start))) : 0,
    };
  }

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line) continue;
    const next = lines[i + 1];

    if (t >= line.start - LINE_ANTICIPATION_SEC && t <= line.end + 0.12) {
      return {
        currentLineIndex: i,
        focusLineIndex: i,
        nextLineIndex: next ? i + 1 : -1,
        breakCountdownSec: null,
        breakProgress: 0,
      };
    }

    if (next && t > line.end + 0.12 && t < next.start - LINE_ANTICIPATION_SEC) {
      const gap = next.start - line.end;
      const isBreak = gap >= BREAK_MIN_GAP_SEC;
      return {
        currentLineIndex: isBreak ? -1 : i,
        focusLineIndex: isBreak ? i + 1 : i,
        nextLineIndex: i + 1,
        breakCountdownSec: isBreak ? next.start - t : null,
        breakProgress: isBreak ? Math.max(0, Math.min(1, (t - line.end) / Math.max(0.1, gap))) : 0,
      };
    }
  }

  const lastIdx = lines.length - 1;
  return {
    currentLineIndex: lastIdx,
    focusLineIndex: lastIdx,
    nextLineIndex: -1,
    breakCountdownSec: null,
    breakProgress: 0,
  };
}

/** Manages the persistent Apple Music Sing multi-line scrolling lyrics DOM. */
export class LyricsOverlayController {
  private readonly container: HTMLElement;
  private readonly onSeekToTime?: (sec: number) => void;
  private readonly onProvideLyrics?: () => void;
  private readonly onOpenSavedSongs?: () => void;
  private baseTrack: LyricsTrack | null = null;
  private effectiveTrack: LyricsTrack | null = null;
  private userOffsetMs = 0;
  private showRomanization = false;
  private renderMode: 'empty' | 'plain' | 'synced' = 'empty';
  private lastPlainKey = '';

  // Persistent DOM handles for synced Apple Music Sing mode
  private viewportEl: HTMLDivElement | null = null;
  private breakBadgeEl: HTMLDivElement | null = null;
  private breakCountdownEl: HTMLSpanElement | null = null;
  private breakFillEl: HTMLSpanElement | null = null;
  private standbyRowEl: HTMLDivElement | null = null;
  private lineNodes: LineDomNode[] = [];

  // Manual scroll override tracking (~3.5 s pause before auto-scroll resumes)
  private userScrollUntilMs = 0;
  private programmaticScrollUntilMs = 0;
  private userScrollResumeTimer: number | null = null;

  private lastActiveLineIndex = -2;
  private lastFocusLineIndex = -2;
  private lastNextLineIndex = -2;
  private lastBreakSecond = -1;
  private lastBreakFillPct = -1;
  private lastSongTimeSec = 0;
  private cachedSongCount = 0;
  private hasActiveSong = false;
  private importLoadingMessage: string | null = null;

  public constructor(
    container: HTMLElement,
    options?: {
      readonly onSeekToTime?: (sec: number) => void;
      readonly onProvideLyrics?: () => void;
      readonly onOpenSavedSongs?: () => void;
    },
  ) {
    this.container = container;
    this.onSeekToTime = options?.onSeekToTime;
    this.onProvideLyrics = options?.onProvideLyrics;
    this.onOpenSavedSongs = options?.onOpenSavedSongs;
    this.renderEmpty();
  }

  /** Update the OPFS cached song count surfaced subtly in the idle welcome state. */
  public setCachedSongCount(count: number): void {
    if (this.cachedSongCount === count) return;
    this.cachedSongCount = Math.max(0, count);
    if (this.renderMode === 'empty') {
      this.renderEmpty();
    }
  }

  /** Indicate whether a song is currently loaded/active so the onboarding welcome stage stays hidden. */
  public setHasActiveSong(active: boolean): void {
    if (this.hasActiveSong === active) return;
    this.hasActiveSong = active;
    if (this.renderMode === 'empty') {
      this.renderEmpty();
    }
  }

  /** Show or clear an animated loading message in the stage while buffering/recording before lyrics arrive. */
  public setImportLoadingState(message: string | null): void {
    const normalized = message && message.trim() ? message.trim() : null;
    if (this.importLoadingMessage === normalized) return;
    this.importLoadingMessage = normalized;
    if (this.renderMode === 'empty') {
      this.renderEmpty();
    }
  }

  /** Load a new lyrics track and build persistent DOM nodes once. */
  public setTrack(track: LyricsTrack | null, userOffsetMs = 0): void {
    this.baseTrack = track;
    this.userOffsetMs = userOffsetMs;
    this.effectiveTrack = track ? applyOffsetToTrack(track, userOffsetMs) : null;
    this.rebuildDomForActiveTrack();
    this.update(0);
  }

  /** Apply an incremental user lyric timing nudge in milliseconds (`±100 ms` steps) without DOM rebuild. */
  public setUserOffsetMs(offsetMs: number): void {
    this.userOffsetMs = offsetMs;
    this.effectiveTrack = this.baseTrack ? applyOffsetToTrack(this.baseTrack, offsetMs) : null;
    if (this.renderMode === 'synced' && this.effectiveTrack) {
      for (let i = 0; i < this.lineNodes.length; i++) {
        const node = this.lineNodes[i];
        const line = this.effectiveTrack.lines[i];
        if (node && line) {
          node.words = getDisplayWords(line);
          node.startSec = line.start;
        }
      }
      this.update(this.lastSongTimeSec);
    }
  }

  public getUserOffsetMs(): number {
    return this.userOffsetMs;
  }

  /** Toggle romanized subtitle rendering beneath the active line. */
  public setShowRomanization(show: boolean): void {
    if (this.showRomanization === show) return;
    this.showRomanization = show;
    this.rebuildDomForActiveTrack();
    this.update(this.lastSongTimeSec);
  }

  public getShowRomanization(): boolean {
    return this.showRomanization;
  }

  /** Update active line glide, 3-dot break indicator, and 60 fps `--fill` word sweeps. */
  public update(songTimeSec: number): void {
    this.lastSongTimeSec = songTimeSec;
    const track = this.effectiveTrack;
    if (!track || (track.lines.length === 0 && !track.plainLyrics.trim())) {
      if (this.renderMode !== 'empty') {
        this.renderEmpty();
      }
      return;
    }

    if (!track.isSynced || track.lines.length === 0) {
      const plainKey = `plain:${track.plainLyrics.length}:${this.showRomanization}`;
      if (this.renderMode !== 'plain' || this.lastPlainKey !== plainKey) {
        this.lastPlainKey = plainKey;
        this.renderPlainLyrics(track.plainLyrics);
      }
      return;
    }

    if (this.renderMode !== 'synced') {
      this.rebuildSyncedDom(track);
    }

    const snap = resolveLyricsWindowState(track.lines, songTimeSec);
    const lineStructureChanged =
      snap.currentLineIndex !== this.lastActiveLineIndex ||
      snap.focusLineIndex !== this.lastFocusLineIndex ||
      snap.nextLineIndex !== this.lastNextLineIndex;

    if (lineStructureChanged) {
      this.applyLineStatesAndScroll(snap, this.lastFocusLineIndex === -2);
      this.lastActiveLineIndex = snap.currentLineIndex;
      this.lastFocusLineIndex = snap.focusLineIndex;
      this.lastNextLineIndex = snap.nextLineIndex;
    }

    this.updateBreakIndicator(snap);

    if (snap.currentLineIndex >= 0) {
      const activeNode = this.lineNodes[snap.currentLineIndex];
      if (activeNode) {
        this.updateActiveLineWordFills(activeNode, songTimeSec);
      }
    }
  }

  private rebuildDomForActiveTrack(): void {
    const track = this.effectiveTrack;
    if (!track || (track.lines.length === 0 && !track.plainLyrics.trim())) {
      this.renderEmpty();
      return;
    }
    if (!track.isSynced || track.lines.length === 0) {
      this.lastPlainKey = `plain:${track.plainLyrics.length}:${this.showRomanization}`;
      this.renderPlainLyrics(track.plainLyrics);
      return;
    }
    this.rebuildSyncedDom(track);
  }

  private rebuildSyncedDom(track: LyricsTrack): void {
    this.renderMode = 'synced';
    this.lastActiveLineIndex = -2;
    this.lastFocusLineIndex = -2;
    this.lastNextLineIndex = -2;
    this.lastBreakSecond = -1;
    this.lastBreakFillPct = -1;
    this.lineNodes = [];

    const wrapper = document.createElement('div');
    wrapper.className = 'w-full flex flex-col items-start text-left select-none min-w-0';

    // Top cue row: 3 pulsing dots instrumental break badge + optional standby cue during breaks
    const topCueRow = document.createElement('div');
    topCueRow.className = 'flex flex-wrap items-center gap-3 min-h-[28px] mb-1.5';

    const breakBadge = document.createElement('div');
    breakBadge.dataset['testid'] = 'instrumental-break-badge';
    breakBadge.className =
      'hidden items-center gap-2.5 px-3.5 py-1.5 rounded-full bg-violet-500/20 border border-violet-400/40 text-violet-100 text-xs font-semibold tracking-wide';

    const dotsWrap = document.createElement('span');
    dotsWrap.className = 'inline-flex items-center gap-1.5';
    dotsWrap.setAttribute('aria-hidden', 'true');
    for (let d = 0; d < 3; d++) {
      const dot = document.createElement('span');
      dot.className = 'ams-break-dot';
      dotsWrap.appendChild(dot);
    }

    const countdownSpan = document.createElement('span');
    countdownSpan.className = 'tabular-nums text-violet-100';
    countdownSpan.textContent = 'Instrumental';

    const progressTrack = document.createElement('span');
    progressTrack.className = 'w-14 h-1 rounded-full bg-white/15 overflow-hidden';
    const progressFill = document.createElement('span');
    progressFill.className = 'block h-full bg-gradient-to-r from-violet-400 to-sky-400 transition-all duration-150';
    progressFill.style.width = '0%';
    progressTrack.appendChild(progressFill);

    breakBadge.append(dotsWrap, countdownSpan, progressTrack);

    const standbyRow = document.createElement('div');
    standbyRow.className = 'hidden text-sm font-medium text-zinc-400 tracking-wide';
    standbyRow.textContent = 'Get ready…';

    topCueRow.append(breakBadge, standbyRow);

    // Scrollable multi-line Apple Music Sing viewport
    const viewport = document.createElement('div');
    viewport.dataset['testid'] = 'lyrics-viewport';
    viewport.dataset['userScrolling'] = 'false';
    viewport.className = 'ams-lyrics-viewport w-full min-w-0';

    const markUserScrolling = (): void => {
      this.userScrollUntilMs = performance.now() + USER_SCROLL_PAUSE_MS;
      viewport.dataset['userScrolling'] = 'true';
      if (this.userScrollResumeTimer !== null) {
        window.clearTimeout(this.userScrollResumeTimer);
      }
      this.userScrollResumeTimer = window.setTimeout(() => {
        this.userScrollResumeTimer = null;
        if (performance.now() >= this.userScrollUntilMs - 40) {
          viewport.dataset['userScrolling'] = 'false';
          if (this.lastFocusLineIndex >= 0) {
            this.scrollToFocusLine(this.lastFocusLineIndex, false);
          }
        }
      }, USER_SCROLL_PAUSE_MS + 50);
    };

    viewport.addEventListener('wheel', markUserScrolling, { passive: true });
    viewport.addEventListener('touchstart', markUserScrolling, { passive: true });
    viewport.addEventListener('scroll', () => {
      if (performance.now() > this.programmaticScrollUntilMs) {
        markUserScrolling();
      }
    }, { passive: true });

    const trackEl = document.createElement('div');
    trackEl.className = 'ams-lyrics-track w-full min-w-0';

    for (let i = 0; i < track.lines.length; i++) {
      const line = track.lines[i];
      if (!line) continue;
      const displayWords = getDisplayWords(line);

      const lineEl = document.createElement('div');
      lineEl.className = 'ams-lyric-line';
      lineEl.dataset['lineIndex'] = String(i);
      lineEl.dataset['lineState'] = 'upcoming';

      const lineIndex = i;
      lineEl.addEventListener('click', () => {
        const node = this.lineNodes[lineIndex];
        if (!node || !this.onSeekToTime) return;
        this.userScrollUntilMs = 0;
        viewport.dataset['userScrolling'] = 'false';
        this.onSeekToTime(Math.max(0, node.startSec));
      });

      const wordsEl = document.createElement('div');
      wordsEl.className =
        'flex flex-wrap items-baseline justify-start gap-x-2.5 gap-y-1 text-2xl sm:text-3xl md:text-[2.35rem] font-black tracking-tight leading-[1.18] max-w-full';

      const romTexts = this.showRomanization
        ? displayWords.map((word) => (word.romanized && word.romanized.trim()) || romanizeForCtc(word.word))
        : [];
      const hasReadableRomaji = this.showRomanization && /[a-z0-9]/i.test(romTexts.join(' '));

      let romanizedEl: HTMLDivElement | null = null;
      if (hasReadableRomaji) {
        romanizedEl = document.createElement('div');
        romanizedEl.className =
          'hidden mt-1.5 flex-wrap items-center justify-start gap-x-2 gap-y-0.5 text-sm sm:text-base font-medium tracking-wide text-sky-300/90';
      }

      const wordNodes: WordDomNode[] = [];
      for (let wIdx = 0; wIdx < displayWords.length; wIdx++) {
        const word = displayWords[wIdx];
        if (!word) continue;
        const span = document.createElement('span');
        span.className = 'ams-word';
        span.dataset['wordState'] = 'upcoming';
        span.style.setProperty('--fill', '0%');
        span.textContent = word.word;
        wordsEl.appendChild(span);

        let romSpan: HTMLSpanElement | null = null;
        if (romanizedEl) {
          romSpan = document.createElement('span');
          romSpan.className = 'transition-colors duration-150';
          romSpan.textContent = romTexts[wIdx] ?? '';
          romanizedEl.appendChild(romSpan);
        }

        wordNodes.push({
          span,
          romSpan,
          lastState: 'upcoming',
          lastFillBucket: 0,
        });
      }

      lineEl.appendChild(wordsEl);
      if (romanizedEl) {
        lineEl.appendChild(romanizedEl);
      }
      trackEl.appendChild(lineEl);

      this.lineNodes.push({
        lineEl,
        wordsEl,
        romanizedEl,
        wordNodes,
        words: displayWords,
        startSec: line.start,
        lastVisualState: 'upcoming',
      });
    }

    viewport.appendChild(trackEl);
    wrapper.append(topCueRow, viewport);

    this.container.textContent = '';
    this.container.appendChild(wrapper);

    this.viewportEl = viewport;
    this.breakBadgeEl = breakBadge;
    this.breakCountdownEl = countdownSpan;
    this.breakFillEl = progressFill;
    this.standbyRowEl = standbyRow;
  }

  private applyLineStatesAndScroll(snap: ActiveLyricSnapshot, snapImmediately: boolean): void {
    // Clear dynamic data-testid markers from previous active/next lines
    if (this.lastActiveLineIndex >= 0) {
      const prevNode = this.lineNodes[this.lastActiveLineIndex];
      if (prevNode) {
        prevNode.wordsEl.removeAttribute('data-testid');
        if (prevNode.romanizedEl) {
          prevNode.romanizedEl.removeAttribute('data-testid');
          prevNode.romanizedEl.classList.remove('flex');
          prevNode.romanizedEl.classList.add('hidden');
        }
      }
    }
    if (this.lastNextLineIndex >= 0) {
      const prevNext = this.lineNodes[this.lastNextLineIndex];
      prevNext?.wordsEl.removeAttribute('data-testid');
    }

    // Update each line's visual state slot
    for (let i = 0; i < this.lineNodes.length; i++) {
      const node = this.lineNodes[i];
      if (!node) continue;
      const nextVisual = classifyLineVisualState(i, snap.currentLineIndex, snap.focusLineIndex);
      if (node.lastVisualState !== nextVisual) {
        node.lastVisualState = nextVisual;
        node.lineEl.dataset['lineState'] = nextVisual;
      }

      // Ensure non-active lines have clean reset word states when entering/leaving focus
      if (i !== snap.currentLineIndex) {
        const targetState: 'past' | 'upcoming' = i < snap.focusLineIndex ? 'past' : 'upcoming';
        const targetFill = targetState === 'past' ? 100 : 0;
        for (const wn of node.wordNodes) {
          if (wn.lastState !== targetState) {
            wn.lastState = targetState;
            wn.lastFillBucket = targetFill * 2;
            wn.span.dataset['wordState'] = targetState;
            wn.span.style.setProperty('--fill', `${targetFill}%`);
            if (wn.romSpan) {
              wn.romSpan.className = 'transition-colors duration-150';
            }
          }
        }
      }
    }

    // Assign canonical data-testid markers to current, romanized, and next lines
    if (snap.currentLineIndex >= 0) {
      const activeNode = this.lineNodes[snap.currentLineIndex];
      if (activeNode) {
        activeNode.wordsEl.dataset['testid'] = 'current-lyric-line';
        if (activeNode.romanizedEl) {
          activeNode.romanizedEl.classList.remove('hidden');
          activeNode.romanizedEl.classList.add('flex');
          activeNode.romanizedEl.dataset['testid'] = 'romanized-lyric-line';
        }
      }
      if (this.standbyRowEl) {
        this.standbyRowEl.classList.add('hidden');
        this.standbyRowEl.removeAttribute('data-testid');
      }
    } else if (this.standbyRowEl) {
      this.standbyRowEl.textContent = snap.nextLineIndex >= 0 ? 'Get ready…' : '♪ ♪ ♪';
      this.standbyRowEl.dataset['testid'] = 'current-lyric-line';
      this.standbyRowEl.classList.remove('hidden');
    }

    if (snap.nextLineIndex >= 0 && snap.nextLineIndex !== snap.currentLineIndex) {
      const nextNode = this.lineNodes[snap.nextLineIndex];
      if (nextNode) {
        nextNode.wordsEl.dataset['testid'] = 'next-lyric-line';
      }
    }

    // Smoothly scroll focusLineIndex into the focal band unless user is actively scrolling
    this.scrollToFocusLine(snap.focusLineIndex, snapImmediately);
  }

  private scrollToFocusLine(focusLineIndex: number, snapImmediately: boolean): void {
    const viewport = this.viewportEl;
    const targetNode = this.lineNodes[focusLineIndex];
    if (!viewport || !targetNode) return;
    if (!snapImmediately && performance.now() < this.userScrollUntilMs) {
      return;
    }

    const viewportH = viewport.clientHeight || 256;
    const anchorY = viewportH * 0.34;
    const lineOffsetTop = targetNode.lineEl.offsetTop;
    const lineHeight = targetNode.lineEl.offsetHeight;
    const targetCenterY = lineHeight > 0 ? lineOffsetTop + lineHeight * 0.5 : focusLineIndex * 58 + 90;
    const targetScrollTop = Math.max(0, Math.round(targetCenterY - anchorY));

    this.programmaticScrollUntilMs = performance.now() + (snapImmediately ? 120 : 520);
    if (typeof viewport.scrollTo === 'function') {
      viewport.scrollTo({ top: targetScrollTop, behavior: snapImmediately ? 'auto' : 'smooth' });
    } else {
      viewport.scrollTop = targetScrollTop;
    }
  }

  private updateBreakIndicator(snap: ActiveLyricSnapshot): void {
    const badge = this.breakBadgeEl;
    const countdown = this.breakCountdownEl;
    const fill = this.breakFillEl;
    if (!badge || !countdown || !fill) return;

    const showBreak = snap.breakCountdownSec !== null && snap.breakCountdownSec >= 0.5;
    if (!showBreak) {
      if (!badge.classList.contains('hidden')) {
        badge.classList.remove('inline-flex');
        badge.classList.add('hidden');
        this.lastBreakSecond = -1;
        this.lastBreakFillPct = -1;
      }
      return;
    }

    badge.classList.remove('hidden');
    badge.classList.add('inline-flex');
    const secCeil = Math.ceil(snap.breakCountdownSec ?? 0);
    if (secCeil !== this.lastBreakSecond) {
      this.lastBreakSecond = secCeil;
      countdown.textContent = `Instrumental · ${secCeil}s`;
    }
    const pct = Math.max(0, Math.min(100, Math.round(snap.breakProgress * 100)));
    if (pct !== this.lastBreakFillPct) {
      this.lastBreakFillPct = pct;
      fill.style.width = `${pct}%`;
    }
  }

  private updateActiveLineWordFills(node: LineDomNode, songTimeSec: number): void {
    for (let i = 0; i < node.wordNodes.length; i++) {
      const wn = node.wordNodes[i];
      const word = node.words[i];
      if (!wn || !word) continue;

      const fillPct = computeWordFillPercent(word, songTimeSec);
      const nextState: 'upcoming' | 'active' | 'past' =
        fillPct <= 0 ? 'upcoming' : fillPct >= 100 ? 'past' : 'active';
      const fillBucket = Math.round(fillPct * 2); // 0.5% granularity for buttery 60 fps

      if (wn.lastState !== nextState) {
        wn.lastState = nextState;
        wn.span.dataset['wordState'] = nextState;
        if (wn.romSpan) {
          wn.romSpan.className =
            nextState === 'active'
              ? 'text-amber-300 font-semibold transition-colors duration-150'
              : nextState === 'past'
                ? 'text-sky-200 transition-colors duration-150'
                : 'text-sky-300/75 transition-colors duration-150';
        }
      }

      if (wn.lastFillBucket !== fillBucket) {
        wn.lastFillBucket = fillBucket;
        wn.span.style.setProperty('--fill', `${fillPct.toFixed(1)}%`);
      }
    }
  }

  private renderPlainLyrics(plain: string): void {
    this.renderMode = 'plain';
    this.clearSyncedRefs();
    const lines = plain
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    this.container.innerHTML = `
      <div class="w-full max-w-3xl px-5 py-4 rounded-2xl stage-glass text-left">
        <div class="text-xs uppercase tracking-widest text-amber-300/90 font-semibold mb-2">
          Plain Lyrics · Auto-syncs to vocals once separated
        </div>
        <div data-testid="lyrics-viewport" class="ams-lyrics-viewport !h-[210px] space-y-1.5 text-base sm:text-lg text-zinc-200 pr-2">
          ${lines.map((line) => `<p>${escapeHtml(line)}</p>`).join('')}
        </div>
      </div>
    `;
  }

  private renderEmpty(): void {
    this.renderMode = 'empty';
    this.clearSyncedRefs();

    if (this.importLoadingMessage) {
      this.container.innerHTML = `
        <div data-testid="lyrics-loading-state" class="w-full max-w-2xl text-left select-none py-4">
          <div class="inline-flex items-center gap-3 px-4 py-2 rounded-full stage-glass border-violet-400/35 text-sm font-semibold text-violet-100">
            <svg class="w-4 h-4 animate-spin text-violet-300 shrink-0" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="2.5" stroke-opacity="0.25"></circle>
              <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"></path>
            </svg>
            <span>${escapeHtml(this.importLoadingMessage)}</span>
          </div>
          <p class="mt-3 text-sm text-zinc-400 leading-relaxed max-w-xl">
            Synced lyrics will appear automatically as soon as they resolve — or click <span class="text-zinc-200 font-medium">2. Lyrics</span> above to paste your own.
          </p>
        </div>
      `;
      return;
    }

    if (this.hasActiveSong) {
      this.container.innerHTML = `
        <div data-testid="empty-lyrics-hint" class="w-full max-w-xl text-left select-none py-2">
          <div class="inline-flex items-center gap-2.5 px-3.5 py-2 rounded-full stage-glass border-white/12 text-xs text-zinc-300">
            <span>No lyrics found for this track —</span>
            <button
              type="button"
              data-testid="empty-provide-lyrics-btn"
              class="font-semibold text-violet-300 hover:text-white underline underline-offset-2 transition cursor-pointer"
            >Provide Lyrics</button>
          </div>
        </div>
      `;
      const btn = this.container.querySelector<HTMLButtonElement>('[data-testid="empty-provide-lyrics-btn"]');
      btn?.addEventListener('click', () => this.onProvideLyrics?.());
      return;
    }

    const cacheHintHtml =
      this.cachedSongCount > 0
        ? `<button
             type="button"
             data-testid="welcome-cache-hint"
             data-action="open-cache"
             class="mt-4 inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-violet-500/15 hover:bg-violet-500/25 border border-violet-400/35 hover:border-violet-300/60 text-xs font-medium text-violet-200 hover:text-white focus:outline-none focus:ring-2 focus:ring-violet-400/60 transition cursor-pointer"
           >
             <span class="w-2 h-2 rounded-full bg-emerald-400 shrink-0"></span>
             <span>${this.cachedSongCount} ${this.cachedSongCount === 1 ? 'song' : 'songs'} saved locally for instant replay</span>
             <span aria-hidden="true" class="text-violet-300/90">→</span>
           </button>`
        : '';

    this.container.innerHTML = `
      <div data-testid="welcome-stage" class="w-full max-w-2xl text-left select-none py-4">
        <h2 class="text-3xl sm:text-4xl font-black tracking-tight text-white/95 leading-[1.15]">
          Upload any song or music video to start singing
        </h2>
        <p class="mt-3 text-sm sm:text-base text-zinc-300/85 leading-relaxed max-w-xl">
          Vocals are removed right in your browser with synced lyrics and a live melody guide. Your files never leave this device.
        </p>
        ${cacheHintHtml}
      </div>
    `;
    const cacheBtn = this.container.querySelector<HTMLButtonElement>('[data-testid="welcome-cache-hint"]');
    cacheBtn?.addEventListener('click', () => this.onOpenSavedSongs?.());
  }

  private clearSyncedRefs(): void {
    if (this.userScrollResumeTimer !== null) {
      window.clearTimeout(this.userScrollResumeTimer);
      this.userScrollResumeTimer = null;
    }
    this.viewportEl = null;
    this.breakBadgeEl = null;
    this.breakCountdownEl = null;
    this.breakFillEl = null;
    this.standbyRowEl = null;
    this.lineNodes = [];
    this.lastActiveLineIndex = -2;
    this.lastFocusLineIndex = -2;
    this.lastNextLineIndex = -2;
  }
}

function getDisplayWords(line: LyricLine): readonly LyricWord[] {
  if (line.words.length > 0) {
    return line.words;
  }
  return interpolateLineWords(line).words;
}
