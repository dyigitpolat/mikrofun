/**
 * Tells iOS what this page uses sound for. By default iOS treats Web Audio like interface sounds
 * and silences it whenever the ring/silent switch is on; as `playback` it is heard like any music
 * app (https://bugs.webkit.org/show_bug.cgi?id=237322). The microphone needs `play-and-record`
 * instead: iOS refuses to record in a playback-only session.
 */

type AudioSessionType = 'playback' | 'play-and-record';

interface NavigatorWithAudioSession {
  readonly audioSession?: { type: string };
}

let microphoneInUse = false;

function setType(type: AudioSessionType): void {
  const session = (navigator as NavigatorWithAudioSession).audioSession;
  if (!session || session.type === type) return;
  try {
    session.type = type;
  } catch {
    // Only affects the silent switch, so carry on with the browser's default.
  }
}

/** Call before playing music. */
export function claimPlaybackSession(): void {
  if (!microphoneInUse) setType('playback');
}

/** Call with `true` before asking for the microphone, and `false` once it is released or refused. */
export function setMicrophoneInUse(inUse: boolean): void {
  microphoneInUse = inUse;
  setType(inUse ? 'play-and-record' : 'playback');
}
