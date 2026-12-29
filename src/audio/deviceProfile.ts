/**
 * Memory limits differ wildly between browsers. iOS kills a tab at roughly 1.5 GB, and Safari
 * 26.2+ can balloon by gigabytes just compiling the WebGPU build of ONNX Runtime
 * (https://bugs.webkit.org/show_bug.cgi?id=304810), so those need a lighter setup.
 */

import { MDX_DIM_T, MDX_MEDIUM_DIM_T, MDX_SHORT_DIM_T } from './mdxStft';

export interface DeviceProfile {
  /** iPhone or iPad, where every browser runs on WebKit under a hard per-tab memory limit. */
  readonly isIos: boolean;
  /** What runs the vocal model on the GPU: our own engine where ONNX Runtime's is not safe. */
  readonly gpuEngine: 'onnxruntime' | 'builtin';
  /** Model window length in STFT frames; shorter windows need far less memory. */
  readonly mdxFrames: number;
}

type NavigatorInfo = Pick<Navigator, 'userAgent' | 'maxTouchPoints'>;

export function detectDevice(
  nav: NavigatorInfo | undefined = typeof navigator === 'undefined' ? undefined : navigator,
): DeviceProfile {
  const ua = nav?.userAgent ?? '';
  // iPads ask for desktop sites by default and then claim to be a Mac, but Macs have no touchscreen.
  const isIos = /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && (nav?.maxTouchPoints ?? 0) > 1);
  const isAndroid = /Android/.test(ua);
  const isWebKit = isIos || (/AppleWebKit\//.test(ua) && !/Chrome\/|Chromium\//.test(ua));
  return {
    isIos,
    gpuEngine: isWebKit ? 'builtin' : 'onnxruntime',
    mdxFrames: isIos || isAndroid ? MDX_SHORT_DIM_T : isWebKit ? MDX_MEDIUM_DIM_T : MDX_DIM_T,
  };
}
