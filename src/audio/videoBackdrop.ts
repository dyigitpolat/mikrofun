/**
 * Silent on-stage video backdrop, slaved to the Web Audio master clock.
 *
 * The karaoke stems always play through `KaraokePlaybackEngine`; a backdrop is picture only.
 * `LocalVideoBackdrop` shows the user's own uploaded video, and `YouTubeBackgroundPlayer`
 * implements the same contract for songs that were saved from a YouTube link.
 */

import type { VideoPlaybackStatus } from '../types/karaoke';

/**
 * Looser than the YouTube deadband: a local `<video>` needs up to ~200 ms to resume after a
 * seek, so a tighter threshold would make it chase its own seeks.
 */
const LOCAL_DRIFT_THRESHOLD_SEC = 0.3;

/** Common control surface for every on-stage video backdrop. */
export interface VideoBackdrop {
  play(): void;
  pause(): void;
  /** Move the picture to `masterTimeSec` if it drifted. Returns `true` when it had to seek. */
  syncToMasterClock(masterTimeSec: number): boolean;
  /** True while there is no usable picture (loading, failed, or showing something else). */
  isUnavailable(): boolean;
  destroy(): void;
}

/** Muted, cover-fitted `<video>` playing a local file. */
export class LocalVideoBackdrop implements VideoBackdrop {
  private readonly video: HTMLVideoElement;
  private readonly objectUrl: string;
  private hasPicture = false;
  private destroyed = false;

  constructor(
    container: HTMLElement,
    file: Blob,
    private readonly onStatusChange: (status: VideoPlaybackStatus) => void,
  ) {
    this.objectUrl = URL.createObjectURL(file);
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    video.tabIndex = -1;
    video.setAttribute('aria-hidden', 'true');
    video.dataset['testid'] = 'local-video-backdrop';

    video.addEventListener('loadeddata', () => {
      // Audio-only files in a video container load fine but have no picture.
      this.hasPicture = video.videoWidth > 0;
      this.emit(this.hasPicture ? (video.paused ? 'paused' : 'playing') : 'ambient-fallback');
    });
    video.addEventListener('playing', () => this.emit(this.hasPicture ? 'playing' : 'ambient-fallback'));
    video.addEventListener('pause', () => this.emit(this.hasPicture ? 'paused' : 'ambient-fallback'));
    video.addEventListener('error', () => {
      this.hasPicture = false;
      this.emit('ambient-fallback');
    });

    this.video = video;
    this.emit('loading');
    video.src = this.objectUrl;
    container.replaceChildren(video);
  }

  play(): void {
    // Rejects when the codec is unsupported or the browser blocks it; the stage stays ambient.
    void this.video.play().catch(() => undefined);
  }

  pause(): void {
    this.video.pause();
  }

  syncToMasterClock(masterTimeSec: number): boolean {
    if (this.isUnavailable() || this.video.seeking || !Number.isFinite(masterTimeSec)) {
      return false;
    }
    const target = Math.max(0, Math.min(masterTimeSec, this.video.duration || masterTimeSec));
    if (Math.abs(this.video.currentTime - target) <= LOCAL_DRIFT_THRESHOLD_SEC) {
      return false;
    }
    this.video.currentTime = target;
    return true;
  }

  isUnavailable(): boolean {
    return !this.hasPicture;
  }

  destroy(): void {
    this.destroyed = true;
    this.hasPicture = false;
    this.video.pause();
    this.video.removeAttribute('src');
    this.video.load();
    this.video.remove();
    URL.revokeObjectURL(this.objectUrl);
  }

  private emit(status: VideoPlaybackStatus): void {
    if (!this.destroyed) {
      this.onStatusChange(status);
    }
  }
}
