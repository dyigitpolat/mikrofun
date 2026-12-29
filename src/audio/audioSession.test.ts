/** iPhone sound rules: the audio session type, and doing things within the user's tap. */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { LiveMicTracker } from '../pitch';
import { describeMicError } from '../ui/micControls';
import { claimPlaybackSession, setMicrophoneInUse } from './audioSession';
import { KaraokePlaybackEngine } from './playbackEngine';

const log: string[] = [];

/** An audio context whose hardware starts only when `resume()` is allowed to finish. */
class FakeContext extends EventTarget {
  static resumeNeverFinishes = false;
  state: string = 'suspended';
  currentTime = 0;
  destination = {};
  audioWorklet = { addModule: async () => void log.push('worklet') };
  createGain() {
    const gain = { value: 1, cancelScheduledValues() {}, setValueAtTime() {}, linearRampToValueAtTime() {} };
    return { gain, connect() {}, disconnect() {} };
  }
  async resume(): Promise<void> {
    log.push(`resume from ${this.state}`);
    if (FakeContext.resumeNeverFinishes) return new Promise(() => undefined);
    this.state = 'running';
  }
}

describe('sound on iPhone', () => {
  const session = { type: 'auto' };
  let getUserMedia: () => Promise<MediaStream>;

  beforeEach(() => {
    log.length = 0;
    session.type = 'auto';
    FakeContext.resumeNeverFinishes = false;
    vi.stubGlobal('AudioContext', FakeContext);
    vi.stubGlobal('navigator', {
      userAgent: 'iPhone',
      audioSession: session,
      mediaDevices: {
        getUserMedia: () => {
          log.push(`mic requested as ${session.type}`);
          return getUserMedia();
        },
      },
    });
    setMicrophoneInUse(false);
    session.type = 'auto';
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('plays as media, records as play-and-record, and never downgrades while the mic is open', () => {
    claimPlaybackSession();
    expect(session.type).toBe('playback');
    setMicrophoneInUse(true);
    claimPlaybackSession();
    expect(session.type).toBe('play-and-record');
    setMicrophoneInUse(false);
    expect(session.type).toBe('playback');
  });

  it('does nothing in browsers without audio sessions', () => {
    vi.stubGlobal('navigator', { userAgent: '' });
    expect(() => {
      claimPlaybackSession();
      setMicrophoneInUse(true);
      setMicrophoneInUse(false);
    }).not.toThrow();
  });

  it('wakes suspended or interrupted sound straight away, and never hangs on it', async () => {
    const engine = new KaraokePlaybackEngine();
    const waking = engine.wake();
    expect(log).toEqual(['resume from suspended']);
    expect(session.type).toBe('playback');
    await waking;

    log.length = 0;
    await engine.wake();
    expect(log).toEqual([]);

    vi.useFakeTimers();
    FakeContext.resumeNeverFinishes = true;
    const stuck = new KaraokePlaybackEngine().play();
    await vi.advanceTimersByTimeAsync(1000);
    await expect(stuck).resolves.toBeUndefined();
  });

  it('asks for the microphone within the tap, before waiting on anything', async () => {
    getUserMedia = async () => {
      throw new DOMException('denied', 'NotAllowedError');
    };
    const tracker = new LiveMicTracker(new AudioContext(), () => 0, { onSample: () => undefined });
    setMicrophoneInUse(true);
    const starting = tracker.start();
    // Nothing has been awaited yet, so this is still inside the tap.
    expect(log).toEqual(['mic requested as play-and-record', 'resume from suspended']);
    await expect(starting).rejects.toMatchObject({ name: 'NotAllowedError' });
    expect(tracker.isRunning()).toBe(false);
  });

  it('explains a blocked microphone in terms the user can act on', () => {
    const blocked = new DOMException('The request is not allowed by the user agent…', 'NotAllowedError');
    expect(describeMicError(blocked, true)).toMatch(/Website Settings → Microphone → Allow/);
    expect(describeMicError(blocked, false)).toMatch(/site settings/);
    expect(describeMicError(new DOMException('', 'NotFoundError'), true)).toBe('No microphone was found.');
    expect(describeMicError(new Error('Worklet failed'), true)).toBe('Worklet failed');
  });
});
