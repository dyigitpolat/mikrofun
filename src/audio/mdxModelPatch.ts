/**
 * The MDX model file declares a fixed `[batch, 4, 3072, 256]` input and output, but the network
 * itself is fully convolutional over time, so the same weights run on shorter windows. Rewriting
 * the declared length is all ONNX Runtime needs to accept them, and memory shrinks to match
 * (1177 MB at 256 frames, 376 MB at 64).
 */

import { MDX_DIM_T } from './mdxStft';

/** Protobuf bytes for two consecutive tensor dimensions, `3072` then `256`. */
const FULL_WINDOW_DIMS = [0x0a, 0x03, 0x08, 0x80, 0x18, 0x0a, 0x03, 0x08, 0x80, 0x02] as const;
const FRAMES_OFFSET = 8;

/**
 * Set the declared window length in place. Returns the length the model will accept: `frames`,
 * or the original 256 when this is not the expected model file.
 */
export function setMdxModelFrames(modelBytes: Uint8Array, frames: number): number {
  const matches: number[] = [];
  for (let at = modelBytes.indexOf(FULL_WINDOW_DIMS[0]); at !== -1; at = modelBytes.indexOf(FULL_WINDOW_DIMS[0], at + 1)) {
    if (FULL_WINDOW_DIMS.every((byte, i) => modelBytes[at + i] === byte)) {
      matches.push(at);
    }
  }
  // Exactly one input and one output declaration.
  if (matches.length !== 2 || frames <= 0 || frames >= 1 << 14) {
    return MDX_DIM_T;
  }
  for (const at of matches) {
    // A two-byte varint, matching the size of the original so nothing else moves.
    modelBytes[at + FRAMES_OFFSET] = (frames & 0x7f) | 0x80;
    modelBytes[at + FRAMES_OFFSET + 1] = frames >> 7;
  }
  return frames;
}
