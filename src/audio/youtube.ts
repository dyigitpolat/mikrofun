/**
 * Muted YouTube IFrame backdrop for songs that were saved from a YouTube link.
 *
 * Why YouTube is strictly a slaved visual backdrop:
 * YouTube's IFrame Player API does not expose raw PCM audio, and `getCurrentTime()`
 * polls coarsely (~100-250 ms jitter). Therefore Web Audio drives the karaoke
 * clock, and we only seek the muted YouTube video when drift exceeds 150 ms.
 */

import type { VideoPlaybackStatus } from '../types/karaoke';
import type { VideoBackdrop } from './videoBackdrop';

const DEFAULT_DRIFT_THRESHOLD_SEC = 0.15;

/** YouTube IFrame player state constants from the official IFrame Player API. */
export const YT_PLAYER_STATE = {
  UNSTARTED: -1,
  ENDED: 0,
  PLAYING: 1,
  PAUSED: 2,
  BUFFERING: 3,
  CUED: 5,
} as const;

/**
 * Map a raw YouTube IFrame Player API numeric state code to a typed `VideoPlaybackStatus`.
 */
export function mapYouTubePlayerState(stateCode: number): VideoPlaybackStatus {
  switch (stateCode) {
    case YT_PLAYER_STATE.UNSTARTED:
    case YT_PLAYER_STATE.CUED:
      return 'loading';
    case YT_PLAYER_STATE.ENDED:
      return 'ended';
    case YT_PLAYER_STATE.PLAYING:
      return 'playing';
    case YT_PLAYER_STATE.PAUSED:
      return 'paused';
    case YT_PLAYER_STATE.BUFFERING:
      return 'buffering';
    default:
      return 'idle';
  }
}

interface YouTubeIFramePlayer {
  playVideo(): void;
  pauseVideo(): void;
  seekTo(seconds: number, allowSeekAhead: boolean): void;
  mute(): void;
  getCurrentTime(): number;
  getDuration(): number;
  getPlayerState(): number;
  getVideoData?(): { video_id?: string };
  destroy(): void;
}

interface YouTubeNamespace {
  Player: new (
    element: HTMLElement | string,
    config: {
      videoId: string;
      playerVars: Record<string, string | number>;
      events?: {
        onReady?: () => void;
        onStateChange?: (event: { data: number }) => void;
        onError?: (event: { data: number }) => void;
      };
    }
  ) => YouTubeIFramePlayer;
}

interface WindowWithYouTube extends Window {
  YT?: YouTubeNamespace;
  onYouTubeIframeAPIReady?: () => void;
}

/**
 * Pure drift decision helper: only seek the muted video when drift exceeds the deadband
 * (default 150 ms) so minor IFrame polling jitter never causes visual micro-stutters.
 */
export function shouldSeekVideoForDrift(
  masterTimeSec: number,
  videoTimeSec: number,
  driftThresholdSec: number = DEFAULT_DRIFT_THRESHOLD_SEC
): boolean {
  if (!Number.isFinite(masterTimeSec) || !Number.isFinite(videoTimeSec)) {
    return false;
  }
  return Math.abs(masterTimeSec - videoTimeSec) > driftThresholdSec;
}

let iframeApiPromise: Promise<YouTubeNamespace> | null = null;

function loadYouTubeIframeApi(): Promise<YouTubeNamespace> {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return Promise.reject(new Error('YouTube IFrame API requires a browser DOM environment.'));
  }
  const win = window as WindowWithYouTube;
  if (win.YT && typeof win.YT.Player === 'function') {
    return Promise.resolve(win.YT);
  }
  if (iframeApiPromise) {
    return iframeApiPromise;
  }

  iframeApiPromise = new Promise<YouTubeNamespace>((resolve, reject) => {
    const previousReady = win.onYouTubeIframeAPIReady;
    win.onYouTubeIframeAPIReady = () => {
      previousReady?.();
      if (win.YT) {
        resolve(win.YT);
      } else {
        reject(new Error('YouTube IFrame API ready callback fired without window.YT.'));
      }
    };

    const script = document.createElement('script');
    script.src = 'https://www.youtube.com/iframe_api';
    script.async = true;
    script.onerror = () => {
      iframeApiPromise = null;
      reject(new Error('Failed to load YouTube IFrame API script.'));
    };
    document.head.appendChild(script);
  });

  return iframeApiPromise;
}

export interface BackgroundPlayerOptions {
  readonly driftThresholdSec?: number;
  readonly onStatusChange?: (status: VideoPlaybackStatus) => void;
}

/** Muted YouTube IFrame video backdrop synchronized to the Web Audio master clock. */
export class YouTubeBackgroundPlayer implements VideoBackdrop {
  private player: YouTubeIFramePlayer | null = null;
  private ready = false;
  private expectedVideoId: string | null = null;
  private lastPlayerState: number = YT_PLAYER_STATE.UNSTARTED;
  private playbackStatus: VideoPlaybackStatus = 'idle';
  private readonly driftThresholdSec: number;
  private readonly onStatusChange?: (status: VideoPlaybackStatus) => void;

  constructor(options: BackgroundPlayerOptions = {}) {
    this.driftThresholdSec = options.driftThresholdSec ?? DEFAULT_DRIFT_THRESHOLD_SEC;
    this.onStatusChange = options.onStatusChange;
  }

  /** Return the current video duration in seconds (or `0` when unknown/unmounted). */
  getDurationSec(): number {
    if (!this.ready || !this.player) {
      return 0;
    }
    const duration = this.player.getDuration();
    return Number.isFinite(duration) && duration > 0 ? duration : 0;
  }

  /** Mount a chromeless, muted YouTube IFrame inside `container` for the given video ID. */
  async mount(container: HTMLElement, videoId: string): Promise<void> {
    this.destroy();
    this.expectedVideoId = videoId;
    this.emitStatus('loading');

    let yt: YouTubeNamespace;
    try {
      yt = await loadYouTubeIframeApi();
    } catch (error) {
      this.emitStatus('error');
      throw error;
    }

    await new Promise<void>((resolve) => {
      this.player = new yt.Player(container, {
        videoId,
        playerVars: {
          mute: 1,
          controls: 0,
          playsinline: 1,
          modestbranding: 1,
          rel: 0,
          disablekb: 1,
          iv_load_policy: 3,
        },
        events: {
          onReady: () => {
            this.ready = true;
            this.player?.mute();
            resolve();
          },
          onStateChange: (event) => {
            this.lastPlayerState = event.data;
            this.emitStatus(mapYouTubePlayerState(event.data));
          },
          onError: () => this.emitStatus('error'),
        },
      });
    });
  }

  /**
   * Detect when YouTube is unstarted, buffering, or playing a preroll ad
   * (where `getVideoData().video_id` differs from the expected song ID),
   * signaling the UI to dim smoothly to the fallback gradient backdrop.
   */
  isUnavailable(): boolean {
    if (!this.ready || !this.player) {
      return true;
    }
    if (
      this.lastPlayerState === YT_PLAYER_STATE.UNSTARTED ||
      this.lastPlayerState === YT_PLAYER_STATE.CUED ||
      this.lastPlayerState === YT_PLAYER_STATE.BUFFERING
    ) {
      return true;
    }
    const activeId = this.player.getVideoData?.()?.video_id;
    if (this.expectedVideoId && activeId && activeId !== this.expectedVideoId) {
      return true;
    }
    return false;
  }

  /**
   * Slave the muted video playhead to the Web Audio master clock.
   * Returns `true` if a corrective `seekTo` was issued.
   */
  syncToMasterClock(masterTimeSec: number): boolean {
    if (!this.ready || !this.player || this.isUnavailable()) {
      return false;
    }
    const videoTime = this.player.getCurrentTime();
    if (!shouldSeekVideoForDrift(masterTimeSec, videoTime, this.driftThresholdSec)) {
      return false;
    }
    this.player.seekTo(Math.max(0, masterTimeSec), true);
    return true;
  }

  play(): void {
    if (this.ready && this.player) {
      this.player.mute();
      this.player.playVideo();
    }
  }

  pause(): void {
    if (this.ready && this.player) {
      this.player.pauseVideo();
    }
  }

  destroy(): void {
    if (this.player) {
      try {
        this.player.destroy();
      } catch {
        // Ignore teardown errors if the container was already removed from the DOM.
      }
      this.player = null;
    }
    this.ready = false;
    this.expectedVideoId = null;
    this.lastPlayerState = YT_PLAYER_STATE.UNSTARTED;
    this.playbackStatus = 'idle';
  }

  private emitStatus(status: VideoPlaybackStatus): void {
    if (this.playbackStatus === status) {
      return;
    }
    this.playbackStatus = status;
    this.onStatusChange?.(status);
  }
}
