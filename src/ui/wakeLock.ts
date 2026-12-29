/** Keeps the screen on while a song is prepared: a phone that locks itself suspends the page. */
export class ScreenWakeLock {
  private wanted = false;
  private lock: WakeLockSentinel | null = null;

  public constructor() {
    // The browser drops the lock whenever the page is hidden, so take it again on return.
    document.addEventListener('visibilitychange', () => void this.apply());
  }

  public setWanted(wanted: boolean): void {
    if (this.wanted === wanted) return;
    this.wanted = wanted;
    void this.apply();
  }

  private async apply(): Promise<void> {
    try {
      if (!this.wanted) {
        const held = this.lock;
        this.lock = null;
        await held?.release();
      } else if (document.visibilityState === 'visible' && (!this.lock || this.lock.released)) {
        this.lock = (await navigator.wakeLock?.request('screen')) ?? null;
        if (!this.wanted) await this.apply();
      }
    } catch {
      // Unsupported or refused (for example in low power mode); preparation still works.
    }
  }
}
