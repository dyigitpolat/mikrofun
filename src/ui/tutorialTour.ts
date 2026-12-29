/**
 * First-run 6-Card Spotlight Walkthrough Tutorial for MikroFun.
 *
 * Glides a luminous emerald spotlight ring around real live UI controls with a
 * frosted-glass coachmark card, dynamically aligned upward/downward pointer caret,
 * clickable step dots, graceful centered fallback for hidden targets, full keyboard
 * navigation (`ArrowRight`, `ArrowLeft`, `Escape`), and safe `localStorage` persistence
 * (`mikrofun:tutorialSeen:v2`).
 */

export const TUTORIAL_STORAGE_KEY = 'mikrofun:tutorialSeen:v2';

const SPOTLIGHT_PADDING_PX = 6;
const CARD_GAP_PX = 14;
const VIEWPORT_MARGIN_PX = 16;
const CARET_EDGE_MARGIN_PX = 24;

/** One step in the MikroFun interactive onboarding walkthrough. */
export interface TutorialStep {
  readonly id: string;
  readonly targetSelector: string;
  readonly badge: string;
  readonly title: string;
  readonly body: string;
}

/** Minimal geometric rectangle used by pure layout calculations. */
export interface RectLike {
  readonly top: number;
  readonly left: number;
  readonly width: number;
  readonly height: number;
}

/** Computed screen coordinates for the spotlight cutout and coachmark card. */
export interface TutorialLayoutResult {
  readonly spotlight: RectLike;
  readonly cardTop: number;
  readonly cardLeft: number;
  readonly caretLeft: number;
  readonly placement: 'below' | 'above';
}

/** Ordered 6-step spotlight walkthrough featuring classic lyric nods (zero dev jargon). */
export const TUTORIAL_STEPS: readonly TutorialStep[] = [
  {
    id: 'add-a-song',
    targetSelector: '[data-testid="upload-control"]',
    badge: 'Add a Song',
    title: "Tonight's gonna be a good night",
    body: 'Pick any song or music video from your device, or drop it anywhere on the page, to kick off your set. It works in any modern browser, and your file never leaves your device — no accounts needed.',
  },
  {
    id: 'synced-lyrics',
    targetSelector: '[data-testid="open-lyrics-modal"]',
    badge: 'Synced Lyrics',
    title: 'Every single day, every word you say',
    body: 'Synced lyrics scroll across the stage automatically, so you never have to mumble through verse two. If a song is missing lyrics or grabs the wrong match, click Lyrics anytime to choose another version or paste your own.',
  },
  {
    id: 'saved-songs',
    targetSelector: '[data-testid="open-cache-modal"]',
    badge: 'Saved Songs',
    title: 'You can check out any time you like, but you can never leave',
    body: 'Every song you prepare stays saved right on your computer, ready for an instant encore. If you already have songs here, click Saved to jump straight into singing with zero waiting.',
  },
  {
    id: 'take-your-time',
    targetSelector: '[data-testid="import-hud"]',
    badge: 'Take Your Time',
    title: "And I think it's gonna be a long, long time",
    body: 'Vocal removal runs right in your browser, so preparing a track takes a little while and your laptop fans might go brrr. Grab a drink, take your time, and watch your song come together right here.',
  },
  {
    id: 'melody-guide',
    targetSelector: '[data-testid="melody-panel"]',
    badge: 'Melody Guide',
    title: 'Lights will guide you home',
    body: "These floating bars trace the song's melody across the screen — sing higher when they climb, and lower when they dip. As you sing, your voice leaves a glowing trail that lights the bars up emerald-to-gold whenever you're on pitch.",
  },
  {
    id: 'live-mic',
    targetSelector: '[data-testid="mic-toggle-btn"]',
    badge: 'Live Mic',
    title: 'Sing with me, sing for the year',
    body: "Turn on your mic whenever you're ready to light up those bars and rack up points. Speaker Mode is already on (or pop in headphones for extra-crisp tracking), and your mic turns off automatically as soon as the song finishes.",
  },
];

/** Pure layout solver positioning the spotlight cutout, floating card, and caret safely inside the viewport. */
export function computeTutorialLayout(
  targetRect: RectLike,
  viewport: { readonly width: number; readonly height: number },
  cardSize: { readonly width: number; readonly height: number },
): TutorialLayoutResult {
  const vw = Math.max(320, viewport.width);
  const vh = Math.max(320, viewport.height);
  const cw = Math.max(220, Math.min(cardSize.width, vw - VIEWPORT_MARGIN_PX * 2));
  const ch = Math.max(140, cardSize.height);

  const spotlightLeft = Math.max(4, targetRect.left - SPOTLIGHT_PADDING_PX);
  const spotlightTop = Math.max(4, targetRect.top - SPOTLIGHT_PADDING_PX);
  const spotlightWidth = Math.min(
    vw - spotlightLeft - 4,
    Math.max(24, targetRect.width + SPOTLIGHT_PADDING_PX * 2),
  );
  const spotlightHeight = Math.min(
    vh - spotlightTop - 4,
    Math.max(24, targetRect.height + SPOTLIGHT_PADDING_PX * 2),
  );

  const spotlight: RectLike = {
    top: Math.round(spotlightTop),
    left: Math.round(spotlightLeft),
    width: Math.round(spotlightWidth),
    height: Math.round(spotlightHeight),
  };

  const targetCenterX = targetRect.left + targetRect.width / 2;
  const maxCardLeft = Math.max(VIEWPORT_MARGIN_PX, vw - cw - VIEWPORT_MARGIN_PX);
  const cardLeft = Math.round(
    Math.max(VIEWPORT_MARGIN_PX, Math.min(maxCardLeft, targetCenterX - cw / 2)),
  );

  const belowTop = spotlight.top + spotlight.height + CARD_GAP_PX;
  const fitsBelow = belowTop + ch <= vh - VIEWPORT_MARGIN_PX;
  const aboveTop = spotlight.top - CARD_GAP_PX - ch;
  const placement: 'below' | 'above' = fitsBelow || aboveTop < VIEWPORT_MARGIN_PX ? 'below' : 'above';

  const rawTop = placement === 'below' ? belowTop : aboveTop;
  const maxCardTop = Math.max(VIEWPORT_MARGIN_PX, vh - ch - VIEWPORT_MARGIN_PX);
  const cardTop = Math.round(Math.max(VIEWPORT_MARGIN_PX, Math.min(maxCardTop, rawTop)));

  const caretMin = Math.min(CARET_EDGE_MARGIN_PX, cw / 2);
  const caretMax = Math.max(caretMin, cw - CARET_EDGE_MARGIN_PX);
  const caretLeft = Math.round(Math.max(caretMin, Math.min(caretMax, targetCenterX - cardLeft)));

  return {
    spotlight,
    cardTop,
    cardLeft,
    caretLeft,
    placement,
  };
}

/** Return `true` if the user has already completed or dismissed the walkthrough. */
export function isTutorialSeen(storage?: Pick<Storage, 'getItem'> | null): boolean {
  try {
    const store = storage !== undefined ? storage : getDefaultStorage();
    return store?.getItem(TUTORIAL_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

/** Mark the walkthrough as seen in local browser storage without throwing. */
export function markTutorialSeen(storage?: Pick<Storage, 'setItem'> | null): void {
  try {
    const store = storage !== undefined ? storage : getDefaultStorage();
    store?.setItem(TUTORIAL_STORAGE_KEY, '1');
  } catch {
    // Ignore restricted/private browsing storage errors.
  }
}

function getDefaultStorage(): Storage | null {
  try {
    return typeof window !== 'undefined' ? window.localStorage : null;
  } catch {
    return null;
  }
}

export interface TutorialTourOptions {
  readonly onFinish?: () => void;
  readonly onStepChange?: (step: TutorialStep | null) => void;
}

/** Interactive DOM controller for the 6-step MikroFun Spotlight Walkthrough. */
export class TutorialTourController {
  private readonly root: HTMLElement;
  private readonly onFinish?: () => void;
  private readonly onStepChange?: (step: TutorialStep | null) => void;

  private readonly overlayEl: HTMLDivElement;
  private readonly backdropCatcherEl: HTMLDivElement;
  private readonly spotlightRingEl: HTMLDivElement;
  private readonly cardEl: HTMLDivElement;
  private readonly caretEl: HTMLDivElement;
  private readonly badgeEl: HTMLSpanElement;
  private readonly titleEl: HTMLHeadingElement;
  private readonly bodyEl: HTMLParagraphElement;
  private readonly dotsContainer: HTMLDivElement;
  private readonly prevBtn: HTMLButtonElement;
  private readonly nextBtn: HTMLButtonElement;

  private activeIndex = 0;
  private open = false;

  private readonly handleResize = (): void => {
    if (this.open) {
      this.positionCurrentStep();
    }
  };

  private readonly handleKeyDown = (event: KeyboardEvent): void => {
    if (!this.open) return;
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      this.close(false);
    } else if (event.key === 'ArrowRight') {
      event.preventDefault();
      this.goNext();
    } else if (event.key === 'ArrowLeft') {
      event.preventDefault();
      this.goPrev();
    }
  };

  public constructor(root: HTMLElement, options?: TutorialTourOptions) {
    this.root = root;
    this.onFinish = options?.onFinish;
    this.onStepChange = options?.onStepChange;

    const overlay = document.createElement('div');
    overlay.dataset['testid'] = 'tutorial-overlay';
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-modal', 'true');
    overlay.setAttribute('aria-label', 'MikroFun welcome tour');
    overlay.className = 'hidden fixed inset-0 z-[60]';

    // Full-screen click catcher outside the card (transparent when spotlight ring dims, shaded when centered fallback)
    const backdropCatcher = document.createElement('div');
    backdropCatcher.dataset['testid'] = 'tutorial-backdrop';
    backdropCatcher.className = 'absolute inset-0 transition-colors duration-200';
    backdropCatcher.addEventListener('click', () => this.close(false));

    const spotlightRing = document.createElement('div');
    spotlightRing.dataset['testid'] = 'tutorial-spotlight-ring';
    spotlightRing.className =
      'fixed rounded-2xl border-2 border-emerald-400/85 pointer-events-none tutorial-spotlight-ring';

    const card = document.createElement('div');
    card.dataset['testid'] = 'tutorial-card';
    card.className =
      'fixed w-[380px] max-w-[calc(100vw-32px)] stage-glass-strong rounded-2xl p-5 shadow-2xl border border-emerald-400/30 tutorial-card-glide';
    card.addEventListener('click', (e) => e.stopPropagation());

    // Subtle top violet/emerald luminous accent line
    const topGlow = document.createElement('div');
    topGlow.className =
      'pointer-events-none absolute inset-x-6 top-0 h-[2px] rounded-full bg-gradient-to-r from-violet-400/0 via-emerald-400/80 to-sky-400/0';

    const caret = document.createElement('div');
    caret.dataset['testid'] = 'tutorial-caret';
    caret.className =
      'pointer-events-none absolute w-3.5 h-3.5 rotate-45 bg-[#0d0e15] border-l border-t border-emerald-400/40 -top-[8px] -translate-x-1/2';

    const headerRow = document.createElement('div');
    headerRow.className = 'flex items-center justify-between gap-2';

    const badge = document.createElement('span');
    badge.dataset['testid'] = 'tutorial-step-badge';
    badge.className =
      'inline-flex items-center px-2.5 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-400/35 text-xs font-semibold text-emerald-200';

    const skipBtn = document.createElement('button');
    skipBtn.type = 'button';
    skipBtn.dataset['testid'] = 'tutorial-skip-btn';
    skipBtn.className =
      'px-2 py-0.5 rounded-lg text-xs font-medium text-zinc-400 hover:text-white hover:bg-white/10 transition cursor-pointer';
    skipBtn.textContent = 'Skip';
    skipBtn.addEventListener('click', () => this.close(false));

    headerRow.append(badge, skipBtn);

    const title = document.createElement('h3');
    title.dataset['testid'] = 'tutorial-title';
    title.className = 'mt-3 text-base font-extrabold tracking-tight text-white leading-snug';

    const body = document.createElement('p');
    body.dataset['testid'] = 'tutorial-body';
    body.className = 'mt-2 text-xs sm:text-sm text-zinc-300 leading-relaxed';

    const footerRow = document.createElement('div');
    footerRow.className = 'mt-4 pt-3 border-t border-white/10 flex items-center justify-between gap-2';

    const dotsContainer = document.createElement('div');
    dotsContainer.dataset['testid'] = 'tutorial-dots';
    dotsContainer.className = 'flex items-center gap-1.5';

    for (let i = 0; i < TUTORIAL_STEPS.length; i++) {
      const dot = document.createElement('button');
      dot.type = 'button';
      dot.dataset['testid'] = `tutorial-dot-${i}`;
      dot.setAttribute('aria-label', `Go to step ${i + 1}`);
      dot.className = 'h-2 rounded-full transition-all duration-200 cursor-pointer';
      const stepIdx = i;
      dot.addEventListener('click', () => this.showStep(stepIdx));
      dotsContainer.appendChild(dot);
    }

    const navWrap = document.createElement('div');
    navWrap.className = 'flex items-center gap-2';

    const prevBtn = document.createElement('button');
    prevBtn.type = 'button';
    prevBtn.dataset['testid'] = 'tutorial-prev-btn';
    prevBtn.className =
      'hidden px-3 py-1.5 rounded-xl bg-zinc-800/90 hover:bg-zinc-700 text-xs font-medium text-zinc-200 transition cursor-pointer';
    prevBtn.textContent = 'Back';
    prevBtn.addEventListener('click', () => this.goPrev());

    const nextBtn = document.createElement('button');
    nextBtn.type = 'button';
    nextBtn.dataset['testid'] = 'tutorial-next-btn';
    nextBtn.className =
      'px-4 py-1.5 rounded-xl bg-gradient-to-r from-emerald-400 to-teal-300 hover:from-emerald-300 hover:to-teal-200 text-xs font-bold text-zinc-950 shadow-md shadow-emerald-500/25 transition cursor-pointer';
    nextBtn.textContent = 'Next';
    nextBtn.addEventListener('click', () => this.goNext());

    navWrap.append(prevBtn, nextBtn);
    footerRow.append(dotsContainer, navWrap);

    card.append(topGlow, caret, headerRow, title, body, footerRow);
    overlay.append(backdropCatcher, spotlightRing, card);
    this.root.appendChild(overlay);

    this.overlayEl = overlay;
    this.backdropCatcherEl = backdropCatcher;
    this.spotlightRingEl = spotlightRing;
    this.cardEl = card;
    this.caretEl = caret;
    this.badgeEl = badge;
    this.titleEl = title;
    this.bodyEl = body;
    this.dotsContainer = dotsContainer;
    this.prevBtn = prevBtn;
    this.nextBtn = nextBtn;

    window.addEventListener('resize', this.handleResize);
    window.addEventListener('keydown', this.handleKeyDown, true);
  }

  /** Open the walkthrough overlay starting at `fromStep` (default `0`). */
  public start(fromStep = 0): void {
    this.open = true;
    this.overlayEl.classList.remove('hidden');
    this.showStep(Math.max(0, Math.min(TUTORIAL_STEPS.length - 1, fromStep)));
  }

  /** Dismiss the walkthrough, persist seen flag, and optionally focus the URL input. */
  public close(focusUrlInput = false): void {
    if (!this.open) return;
    this.open = false;
    this.overlayEl.classList.add('hidden');
    this.onStepChange?.(null);
    markTutorialSeen();
    if (focusUrlInput) {
      this.onFinish?.();
    }
  }

  public isOpen(): boolean {
    return this.open;
  }

  public destroy(): void {
    if (this.open) {
      this.open = false;
      this.onStepChange?.(null);
    }
    window.removeEventListener('resize', this.handleResize);
    window.removeEventListener('keydown', this.handleKeyDown, true);
    this.overlayEl.remove();
  }

  private goNext(): void {
    if (this.activeIndex >= TUTORIAL_STEPS.length - 1) {
      this.close(true);
      return;
    }
    this.showStep(this.activeIndex + 1);
  }

  private goPrev(): void {
    if (this.activeIndex <= 0) return;
    this.showStep(this.activeIndex - 1);
  }

  private showStep(index: number): void {
    const step = TUTORIAL_STEPS[index];
    if (!step) return;
    this.activeIndex = index;

    const total = TUTORIAL_STEPS.length;
    this.badgeEl.textContent = `${index + 1} / ${total} · ${step.badge}`;
    this.titleEl.textContent = step.title;
    this.bodyEl.textContent = step.body;

    const isFirst = index === 0;
    const isLast = index === total - 1;
    this.prevBtn.classList.toggle('hidden', isFirst);
    this.nextBtn.textContent = isLast ? 'Grab the Mic!' : 'Next';

    const dots = this.dotsContainer.children;
    for (let i = 0; i < dots.length; i++) {
      const dot = dots[i];
      if (!(dot instanceof HTMLElement)) continue;
      const active = i === index;
      dot.className = active
        ? 'h-2 w-5 rounded-full bg-emerald-400 transition-all duration-200 cursor-pointer'
        : 'h-2 w-2 rounded-full bg-white/25 hover:bg-white/50 transition-all duration-200 cursor-pointer';
      dot.setAttribute('aria-current', active ? 'step' : 'false');
    }

    // Notify host BEFORE measuring getBoundingClientRect so dynamic targets (e.g. import-hud preview) are visible
    this.onStepChange?.(step);
    this.positionCurrentStep();
  }

  private positionCurrentStep(): void {
    const step = TUTORIAL_STEPS[this.activeIndex];
    if (!step) return;

    const vw = window.innerWidth || 1440;
    const vh = window.innerHeight || 900;
    const cardRect = this.cardEl.getBoundingClientRect();
    const cardWidth = cardRect.width > 0 ? cardRect.width : Math.min(380, vw - 32);
    const cardHeight = cardRect.height > 0 ? cardRect.height : 220;

    const target = this.root.querySelector<HTMLElement>(step.targetSelector);
    const targetBox = target?.getBoundingClientRect();
    const hasVisibleTarget = Boolean(targetBox && targetBox.width > 0 && targetBox.height > 0);

    if (!hasVisibleTarget || !targetBox) {
      // Graceful fallback when target is hidden (e.g. Melody Ribbon toggled off in Settings)
      this.spotlightRingEl.classList.add('hidden');
      this.caretEl.classList.add('hidden');
      this.backdropCatcherEl.style.backgroundColor = 'rgba(4, 5, 10, 0.78)';
      this.cardEl.dataset['placement'] = 'center';
      this.cardEl.style.top = `${Math.max(VIEWPORT_MARGIN_PX, Math.round((vh - cardHeight) / 2))}px`;
      this.cardEl.style.left = `${Math.max(VIEWPORT_MARGIN_PX, Math.round((vw - cardWidth) / 2))}px`;
      return;
    }

    this.spotlightRingEl.classList.remove('hidden');
    this.caretEl.classList.remove('hidden');
    this.backdropCatcherEl.style.backgroundColor = 'transparent';

    const layout = computeTutorialLayout(
      { top: targetBox.top, left: targetBox.left, width: targetBox.width, height: targetBox.height },
      { width: vw, height: vh },
      { width: cardWidth, height: cardHeight },
    );

    this.spotlightRingEl.style.top = `${layout.spotlight.top}px`;
    this.spotlightRingEl.style.left = `${layout.spotlight.left}px`;
    this.spotlightRingEl.style.width = `${layout.spotlight.width}px`;
    this.spotlightRingEl.style.height = `${layout.spotlight.height}px`;

    this.cardEl.dataset['placement'] = layout.placement;
    this.cardEl.style.top = `${layout.cardTop}px`;
    this.cardEl.style.left = `${layout.cardLeft}px`;
    this.caretEl.style.left = `${layout.caretLeft}px`;

    if (layout.placement === 'above') {
      this.caretEl.className =
        'pointer-events-none absolute w-3.5 h-3.5 rotate-45 bg-[#0d0e15] border-r border-b border-emerald-400/40 -bottom-[8px] -translate-x-1/2';
    } else {
      this.caretEl.className =
        'pointer-events-none absolute w-3.5 h-3.5 rotate-45 bg-[#0d0e15] border-l border-t border-emerald-400/40 -top-[8px] -translate-x-1/2';
    }
  }
}
