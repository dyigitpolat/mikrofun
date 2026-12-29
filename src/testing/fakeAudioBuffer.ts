/** Minimal `AudioBuffer` stand-in for unit tests, which run without Web Audio. */
export class FakeAudioBuffer {
  readonly length: number;
  readonly sampleRate: number;
  readonly numberOfChannels: number;
  readonly duration: number;
  private readonly channels: readonly Float32Array[];

  constructor(options: { numberOfChannels: number; length: number; sampleRate: number }) {
    this.length = options.length;
    this.sampleRate = options.sampleRate;
    this.numberOfChannels = options.numberOfChannels;
    this.duration = options.length / options.sampleRate;
    this.channels = Array.from(
      { length: options.numberOfChannels },
      () => new Float32Array(options.length),
    );
  }

  getChannelData(channel: number): Float32Array {
    const data = this.channels[channel];
    if (!data) throw new RangeError(`No channel ${channel}.`);
    return data;
  }
}

/** Build a stereo buffer from sample functions. */
export function fakeStereo(
  length: number,
  sampleRate: number,
  left: (i: number) => number,
  right: (i: number) => number = left,
): AudioBuffer {
  const buffer = new FakeAudioBuffer({ numberOfChannels: 2, length, sampleRate });
  buffer.getChannelData(0).set(Float32Array.from({ length }, (_, i) => left(i)));
  buffer.getChannelData(1).set(Float32Array.from({ length }, (_, i) => right(i)));
  return buffer as unknown as AudioBuffer;
}
