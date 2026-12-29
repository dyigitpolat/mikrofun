/**
 * Pure-TypeScript Float32Array STFT / iSTFT, mixed-radix N=7680 FFT, cubic resampler,
 * and multi-window overlap-add segmenter matching `UVR-MDX-NET-Voc_FT.onnx`
 * (`audio-separator`'s `uvr_lib_v5/stft.py` + `mdx_separator.py`).
 *
 * Exact UVR-MDX-NET-Voc_FT specs:
 *  - Input / output tensor: `[1, 4, 3072, 256]` (`float32`), channels `[L_re, L_im, R_re, R_im]`
 *  - `n_fft = 7680` (`= 3 * 5 * 512`), `hop_length = 1024`, `dim_f = 3072`, `dim_t = 256`
 *  - `trim = 3840` (`n_fft / 2`), `chunk_size = 1024 * 255 = 261,120` samples (`5.921 s @ 44.1 kHz`)
 *  - Periodic Hann window, `center = true` reflect padding (`3840` each side -> `256` frames)
 *  - Bins `0..2` zeroed before ONNX inference; vocals scaled by `compensate = 1.021`
 */

export const MDX_SAMPLE_RATE = 44100;
export const MDX_N_FFT = 7680;
export const MDX_HOP_LENGTH = 1024;
export const MDX_DIM_F = 3072;
export const MDX_DIM_T = 256;
/** Shorter window for phones: about a third of the memory for ~0.6 dB less separation. */
export const MDX_SHORT_DIM_T = 64;
/** Middle ground for Safari on a Mac, whose GPU buffers may not hold a full window. */
export const MDX_MEDIUM_DIM_T = 128;
export const MDX_TRIM = MDX_N_FFT / 2; // 3840
export const MDX_CHUNK_SIZE = MDX_HOP_LENGTH * (MDX_DIM_T - 1); // 261_120
/** Samples covered by a model window of `frames` STFT frames. */
export function mdxWindowSamples(frames: number): number {
  return MDX_HOP_LENGTH * (frames - 1);
}

export const MDX_COMPENSATE = 1.021;
export const MDX_DEFAULT_OVERLAP = 0.25;

/** Public CORS-verified HuggingFace mirrors for `UVR-MDX-NET-Voc_FT.onnx` (66,762,490 bytes). */
export const DEFAULT_MDX_VOC_FT_URLS: readonly string[] = [
  'https://huggingface.co/aaatmy/uvr-mdx-net-onnx/resolve/main/UVR-MDX-NET-Voc_FT.onnx',
  'https://huggingface.co/LeeAeron/uvr_mdx-net/resolve/main/UVR-MDX-NET-Voc_FT.onnx',
  'https://huggingface.co/masszhou/mdxnet/resolve/main/UVR-MDX-NET-Voc_FT.onnx',
];

/** Default primary CDN URL for `UVR-MDX-NET-Voc_FT.onnx`. */
export const DEFAULT_MDX_VOC_FT_URL: string =
  'https://huggingface.co/aaatmy/uvr-mdx-net-onnx/resolve/main/UVR-MDX-NET-Voc_FT.onnx';

const FFT_P = 15; // 3 * 5
const FFT_Q = 512; // 2^9
const PADDED_LEN = MDX_CHUNK_SIZE + 2 * MDX_TRIM; // 268_800

// ---------------------------------------------------------------------------
// Precomputed Tables & Reusable Workspace for Mixed-Radix N = 7680 = 15 * 512
// ---------------------------------------------------------------------------

/** Periodic Hann window (`torch.hann_window(7680, periodic=True)`). */
const HANN_WINDOW = (() => {
  const w = new Float32Array(MDX_N_FFT);
  const factor = (2 * Math.PI) / MDX_N_FFT;
  for (let n = 0; n < MDX_N_FFT; n++) {
    w[n] = 0.5 * (1 - Math.cos(factor * n));
  }
  return w;
})();

const istftWinSqSumByFrames = new Map<number, Float32Array>();

/** Overlap-add squared-window denominator for a window of `frames` frames, computed once. */
function istftWinSqSum(frames: number): Float32Array {
  const known = istftWinSqSumByFrames.get(frames);
  if (known) {
    return known;
  }
  const denom = new Float32Array(mdxWindowSamples(frames) + 2 * MDX_TRIM);
  for (let t = 0; t < frames; t++) {
    const base = t * MDX_HOP_LENGTH;
    for (let n = 0; n < MDX_N_FFT; n++) {
      const wn = HANN_WINDOW[n] ?? 0;
      denom[base + n] = (denom[base + n] ?? 0) + wn * wn;
    }
  }
  istftWinSqSumByFrames.set(frames, denom);
  return denom;
}

/** Bit-reversal permutation for 512-point radix-2 FFT. */
const BIT_REV_512 = (() => {
  const rev = new Uint16Array(FFT_Q);
  for (let i = 0; i < FFT_Q; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < 9; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    rev[i] = r;
  }
  return rev;
})();

/** Twiddle factors for 512-point radix-2 FFT (`exp(-2j * pi * k / 512)` for `k = 0..255`). */
const TWIDDLE_512_RE = new Float32Array(FFT_Q / 2);
const TWIDDLE_512_IM = new Float32Array(FFT_Q / 2);
for (let k = 0; k < FFT_Q / 2; k++) {
  const angle = (-2 * Math.PI * k) / FFT_Q;
  TWIDDLE_512_RE[k] = Math.cos(angle);
  TWIDDLE_512_IM[k] = Math.sin(angle);
}

/**
 * Inter-stage twiddle factors `W_7680^(p * kq) = exp(-2j * pi * p * kq / 7680)`
 * stored at `p * 512 + kq` for `p = 0..14`, `kq = 0..511`.
 */
const TWIDDLE_7680_RE = new Float32Array(MDX_N_FFT);
const TWIDDLE_7680_IM = new Float32Array(MDX_N_FFT);
for (let p = 0; p < FFT_P; p++) {
  const rowOffset = p * FFT_Q;
  for (let kq = 0; kq < FFT_Q; kq++) {
    const angle = (-2 * Math.PI * p * kq) / MDX_N_FFT;
    TWIDDLE_7680_RE[rowOffset + kq] = Math.cos(angle);
    TWIDDLE_7680_IM[rowOffset + kq] = Math.sin(angle);
  }
}

/** Twiddle constants for radix-5 and radix-3 inside the 15-point (`3 * 5`) DFT. */
const COS_2PI_5 = Math.cos((2 * Math.PI) / 5);
const SIN_2PI_5 = Math.sin((2 * Math.PI) / 5);
const COS_4PI_5 = Math.cos((4 * Math.PI) / 5);
const SIN_4PI_5 = Math.sin((4 * Math.PI) / 5);
const COS_2PI_3 = -0.5;
const SIN_2PI_3 = Math.sqrt(3) / 2;

/** Twiddle factors `W_15^(v * a) = exp(-2j * pi * v * a / 15)` for `a = 0..2`, `v = 0..4`. */
const TWIDDLE_15_RE = new Float32Array(15);
const TWIDDLE_15_IM = new Float32Array(15);
for (let a = 0; a < 3; a++) {
  for (let v = 0; v < 5; v++) {
    const angle = (-2 * Math.PI * a * v) / 15;
    TWIDDLE_15_RE[a * 5 + v] = Math.cos(angle);
    TWIDDLE_15_IM[a * 5 + v] = Math.sin(angle);
  }
}

/** Reusable scratch buffers so STFT / iSTFT perform zero per-frame heap allocations. */
class MdxFftScratch {
  readonly buf512Re = new Float32Array(FFT_Q);
  readonly buf512Im = new Float32Array(FFT_Q);
  readonly stageRe = new Float32Array(MDX_N_FFT);
  readonly stageIm = new Float32Array(MDX_N_FFT);
  readonly inRe = new Float32Array(MDX_N_FFT);
  readonly inIm = new Float32Array(MDX_N_FFT);
  readonly outRe = new Float32Array(MDX_N_FFT);
  readonly outIm = new Float32Array(MDX_N_FFT);
  readonly dft15Re = new Float32Array(15);
  readonly dft15Im = new Float32Array(15);
  /** Sized for the full 256-frame window; shorter windows use the start of it. */
  readonly padded = new Float32Array(PADDED_LEN);
}

const SHARED_SCRATCH = new MdxFftScratch();

/** In-place 512-point radix-2 Cooley-Tukey forward FFT on bit-reversed input arrays. */
function fft512InPlace(re: Float32Array, im: Float32Array): void {
  for (let size = 2; size <= FFT_Q; size <<= 1) {
    const half = size >> 1;
    const step = FFT_Q / size;
    for (let i = 0; i < FFT_Q; i += size) {
      for (let j = 0; j < half; j++) {
        const twIdx = j * step;
        const wr = TWIDDLE_512_RE[twIdx] ?? 1;
        const wi = TWIDDLE_512_IM[twIdx] ?? 0;

        const evenIdx = i + j;
        const oddIdx = evenIdx + half;
        const or = re[oddIdx] ?? 0;
        const oi = im[oddIdx] ?? 0;

        const tr = wr * or - wi * oi;
        const ti = wr * oi + wi * or;
        const er = re[evenIdx] ?? 0;
        const ei = im[evenIdx] ?? 0;

        re[evenIdx] = er + tr;
        im[evenIdx] = ei + ti;
        re[oddIdx] = er - tr;
        im[oddIdx] = ei - ti;
      }
    }
  }
}

/**
 * Exact 7680-point forward complex FFT (`N = 15 * 512 = 3 * 5 * 512`).
 * Reads from `(inRe, inIm)` and writes into `(outRe, outIm)`.
 */
export function fft7680(
  inRe: Float32Array,
  inIm: Float32Array,
  outRe: Float32Array,
  outIm: Float32Array,
  scratch: MdxFftScratch = SHARED_SCRATCH,
): void {
  const { buf512Re, buf512Im, stageRe, stageIm, dft15Re, dft15Im } = scratch;

  // Stage 1: 15 independent 512-point FFTs over strided input `n = q * 15 + p`,
  // followed by multiplication by W_7680^(p * kq).
  for (let p = 0; p < FFT_P; p++) {
    for (let q = 0; q < FFT_Q; q++) {
      const srcIdx = q * FFT_P + p;
      const dstIdx = BIT_REV_512[q] ?? 0;
      buf512Re[dstIdx] = inRe[srcIdx] ?? 0;
      buf512Im[dstIdx] = inIm[srcIdx] ?? 0;
    }
    fft512InPlace(buf512Re, buf512Im);

    const rowOffset = p * FFT_Q;
    if (p === 0) {
      stageRe.set(buf512Re, 0);
      stageIm.set(buf512Im, 0);
    } else {
      for (let kq = 0; kq < FFT_Q; kq++) {
        const idx = rowOffset + kq;
        const wr = TWIDDLE_7680_RE[idx] ?? 1;
        const wi = TWIDDLE_7680_IM[idx] ?? 0;
        const br = buf512Re[kq] ?? 0;
        const bi = buf512Im[kq] ?? 0;
        stageRe[idx] = br * wr - bi * wi;
        stageIm[idx] = br * wi + bi * wr;
      }
    }
  }

  // Stage 2: 512 independent 15-point DFTs factored as `3 * 5` (`p = 3*b + a`, `kp = 5*u + v`).
  for (let kq = 0; kq < FFT_Q; kq++) {
    // 2a: Three 5-point DFTs (for a = 0, 1, 2) + W_15^(a * v) twiddles.
    for (let a = 0; a < 3; a++) {
      const i0 = a * FFT_Q + kq;
      const i1 = (3 + a) * FFT_Q + kq;
      const i2 = (6 + a) * FFT_Q + kq;
      const i3 = (9 + a) * FFT_Q + kq;
      const i4 = (12 + a) * FFT_Q + kq;

      const x0r = stageRe[i0] ?? 0;
      const x0i = stageIm[i0] ?? 0;
      const x1r = stageRe[i1] ?? 0;
      const x1i = stageIm[i1] ?? 0;
      const x2r = stageRe[i2] ?? 0;
      const x2i = stageIm[i2] ?? 0;
      const x3r = stageRe[i3] ?? 0;
      const x3i = stageIm[i3] ?? 0;
      const x4r = stageRe[i4] ?? 0;
      const x4i = stageIm[i4] ?? 0;

      // Symmetric / antisymmetric combinations for radix-5 DFT
      const s14r = x1r + x4r;
      const s14i = x1i + x4i;
      const d14r = x1r - x4r;
      const d14i = x1i - x4i;
      const s23r = x2r + x3r;
      const s23i = x2i + x3i;
      const d23r = x2r - x3r;
      const d23i = x2i - x3i;

      // v = 0
      const y0r = x0r + s14r + s23r;
      const y0i = x0i + s14i + s23i;

      // Real/imag building blocks for v = 1, 4 and v = 2, 3
      const m1r = x0r + COS_2PI_5 * s14r + COS_4PI_5 * s23r;
      const m1i = x0i + COS_2PI_5 * s14i + COS_4PI_5 * s23i;
      const n1r = SIN_2PI_5 * d14r + SIN_4PI_5 * d23r;
      const n1i = SIN_2PI_5 * d14i + SIN_4PI_5 * d23i;

      const m2r = x0r + COS_4PI_5 * s14r + COS_2PI_5 * s23r;
      const m2i = x0i + COS_4PI_5 * s14i + COS_2PI_5 * s23i;
      const n2r = SIN_4PI_5 * d14r - SIN_2PI_5 * d23r;
      const n2i = SIN_4PI_5 * d14i - SIN_2PI_5 * d23i;

      // Forward DFT uses exp(-i*theta) = cos(theta) - i*sin(theta):
      // (d_r + i*d_i) * (-i*sin) = sin*d_i - i*sin*d_r
      const y1r = m1r + n1i;
      const y1i = m1i - n1r;
      const y4r = m1r - n1i;
      const y4i = m1i + n1r;
      const y2r = m2r + n2i;
      const y2i = m2i - n2r;
      const y3r = m2r - n2i;
      const y3i = m2i + n2r;

      const base = a * 5;
      if (a === 0) {
        dft15Re[0] = y0r;
        dft15Im[0] = y0i;
        dft15Re[1] = y1r;
        dft15Im[1] = y1i;
        dft15Re[2] = y2r;
        dft15Im[2] = y2i;
        dft15Re[3] = y3r;
        dft15Im[3] = y3i;
        dft15Re[4] = y4r;
        dft15Im[4] = y4i;
      } else {
        dft15Re[base] = y0r;
        dft15Im[base] = y0i;

        const w1r = TWIDDLE_15_RE[base + 1] ?? 1;
        const w1i = TWIDDLE_15_IM[base + 1] ?? 0;
        dft15Re[base + 1] = y1r * w1r - y1i * w1i;
        dft15Im[base + 1] = y1r * w1i + y1i * w1r;

        const w2r = TWIDDLE_15_RE[base + 2] ?? 1;
        const w2i = TWIDDLE_15_IM[base + 2] ?? 0;
        dft15Re[base + 2] = y2r * w2r - y2i * w2i;
        dft15Im[base + 2] = y2r * w2i + y2i * w2r;

        const w3r = TWIDDLE_15_RE[base + 3] ?? 1;
        const w3i = TWIDDLE_15_IM[base + 3] ?? 0;
        dft15Re[base + 3] = y3r * w3r - y3i * w3i;
        dft15Im[base + 3] = y3r * w3i + y3i * w3r;

        const w4r = TWIDDLE_15_RE[base + 4] ?? 1;
        const w4i = TWIDDLE_15_IM[base + 4] ?? 0;
        dft15Re[base + 4] = y4r * w4r - y4i * w4i;
        dft15Im[base + 4] = y4r * w4i + y4i * w4r;
      }
    }

    // 2b: Five 3-point DFTs (for v = 0..4), storing at kp = 5*u + v.
    for (let v = 0; v < 5; v++) {
      const z0r = dft15Re[v] ?? 0;
      const z0i = dft15Im[v] ?? 0;
      const z1r = dft15Re[5 + v] ?? 0;
      const z1i = dft15Im[5 + v] ?? 0;
      const z2r = dft15Re[10 + v] ?? 0;
      const z2i = dft15Im[10 + v] ?? 0;

      const s12r = z1r + z2r;
      const s12i = z1i + z2i;
      const d12r = z1r - z2r;
      const d12i = z1i - z2i;

      // u = 0 -> kp = v
      const o0 = v * FFT_Q + kq;
      outRe[o0] = z0r + s12r;
      outIm[o0] = z0i + s12i;

      const cr = z0r + COS_2PI_3 * s12r;
      const ci = z0i + COS_2PI_3 * s12i;
      const sr = SIN_2PI_3 * d12r;
      const si = SIN_2PI_3 * d12i;

      // u = 1 -> kp = 5 + v
      const o1 = (5 + v) * FFT_Q + kq;
      outRe[o1] = cr + si;
      outIm[o1] = ci - sr;

      // u = 2 -> kp = 10 + v
      const o2 = (10 + v) * FFT_Q + kq;
      outRe[o2] = cr - si;
      outIm[o2] = ci + sr;
    }
  }
}

/**
 * Exact 7680-point inverse complex FFT via conjugate symmetry (`iFFT(X) = conj(FFT(conj(X))) / N`).
 */
export function ifft7680(
  inRe: Float32Array,
  inIm: Float32Array,
  outRe: Float32Array,
  outIm: Float32Array,
  scratch: MdxFftScratch = SHARED_SCRATCH,
): void {
  const { inRe: conjRe, inIm: conjIm } = scratch;
  for (let i = 0; i < MDX_N_FFT; i++) {
    conjRe[i] = inRe[i] ?? 0;
    conjIm[i] = -(inIm[i] ?? 0);
  }
  fft7680(conjRe, conjIm, outRe, outIm, scratch);
  const invN = 1 / MDX_N_FFT;
  for (let i = 0; i < MDX_N_FFT; i++) {
    outRe[i] = (outRe[i] ?? 0) * invN;
    outIm[i] = -(outIm[i] ?? 0) * invN;
  }
}

/** Reflect-pad a `len`-sample channel by `3840` on both ends (matching PyTorch `F.pad(..., mode='reflect')`). */
function reflectPadChannel(src: Float32Array, dst: Float32Array, len: number): void {
  const copyLen = Math.min(len, src.length);

  // Center region `[MDX_TRIM, MDX_TRIM + len)`
  dst.fill(0, MDX_TRIM, MDX_TRIM + len);
  dst.set(src.subarray(0, copyLen), MDX_TRIM);

  // Left reflect pad: `dst[i] = center[MDX_TRIM - i]`
  for (let i = 0; i < MDX_TRIM; i++) {
    dst[i] = dst[MDX_TRIM + (MDX_TRIM - i)] ?? 0;
  }

  // Right reflect pad: `dst[MDX_TRIM + len + j] = center[len - 2 - j]`
  const rightBase = MDX_TRIM + len;
  for (let j = 0; j < MDX_TRIM; j++) {
    dst[rightBase + j] = dst[MDX_TRIM + (len - 2 - j)] ?? 0;
  }
}

/**
 * Forward MDX STFT matching `uvr_lib_v5/stft.py` + `mdx_separator.py`.
 *
 * Accepts a `261,120`-sample stereo chunk at `44100 Hz` and returns a flat `Float32Array`
 * representing tensor `[1, 4, 3072, 256]` (`[L_re, L_im, R_re, R_im]`).
 * When `zeroLowBins` is `true` (default for MDX ONNX inference), frequency bins `0, 1, 2`
 * are zeroed identically to `spek[:, :, :3, :] *= 0` in `mdx_separator.py`.
 * `frames` below 256 takes a proportionally shorter chunk (`mdxWindowSamples(frames)`).
 */
export function mdxStftForward(
  left: Float32Array,
  right: Float32Array,
  zeroLowBins: boolean = true,
  frames: number = MDX_DIM_T,
): Float32Array {
  const spec = new Float32Array(4 * MDX_DIM_F * frames);
  const { inRe, inIm, outRe, outIm, padded } = SHARED_SCRATCH;
  const channels: readonly [Float32Array, Float32Array] = [left, right];
  const minBin = zeroLowBins ? 3 : 0;

  for (let ch = 0; ch < 2; ch++) {
    const src = channels[ch];
    if (!src) continue;
    reflectPadChannel(src, padded, mdxWindowSamples(frames));

    const reChanOffset = ch * 2 * MDX_DIM_F * frames;
    const imChanOffset = (ch * 2 + 1) * MDX_DIM_F * frames;

    for (let t = 0; t < frames; t++) {
      const frameStart = t * MDX_HOP_LENGTH;
      for (let n = 0; n < MDX_N_FFT; n++) {
        inRe[n] = (padded[frameStart + n] ?? 0) * (HANN_WINDOW[n] ?? 0);
        inIm[n] = 0;
      }

      fft7680(inRe, inIm, outRe, outIm, SHARED_SCRATCH);

      for (let f = minBin; f < MDX_DIM_F; f++) {
        const ftIdx = f * frames + t;
        spec[reChanOffset + ftIdx] = outRe[f] ?? 0;
        spec[imChanOffset + ftIdx] = outIm[f] ?? 0;
      }
    }
  }

  return spec;
}

/**
 * Inverse MDX STFT matching `uvr_lib_v5/stft.py` (`torch.istft(..., center=True)`).
 *
 * Accepts a `[1, 4, 3072, 256]` flat `Float32Array` (`[L_re, L_im, R_re, R_im]`),
 * zero-pads bins `3072..3840`, computes Hermitian-symmetric `7680`-point iFFT,
 * overlap-adds with periodic Hann synthesis window, normalizes by `sum(w^2)`, and
 * trims `3840` samples from both ends -> exact `261,120`-sample stereo audio.
 */
export function mdxStftInverse(
  spec: Float32Array,
  frames: number = MDX_DIM_T,
): {
  readonly left: Float32Array;
  readonly right: Float32Array;
} {
  const { inRe, inIm, outRe, outIm, padded } = SHARED_SCRATCH;
  const windowSamples = mdxWindowSamples(frames);
  const winSqSum = istftWinSqSum(frames);
  const left = new Float32Array(windowSamples);
  const right = new Float32Array(windowSamples);
  const outputs: readonly [Float32Array, Float32Array] = [left, right];
  const invN = 1 / MDX_N_FFT;

  for (let ch = 0; ch < 2; ch++) {
    const outChannel = outputs[ch];
    if (!outChannel) continue;
    padded.fill(0);

    const reChanOffset = ch * 2 * MDX_DIM_F * frames;
    const imChanOffset = (ch * 2 + 1) * MDX_DIM_F * frames;

    for (let t = 0; t < frames; t++) {
      // Populate conjugate of Hermitian-symmetric full 7680-point spectrum so forward fft7680
      // yields `N * realTimeSignal` in `outRe` (`Y[k] = conj(X[k])`, `Y[N-k] = X[k]`).
      inRe.fill(0);
      inIm.fill(0);

      // DC bin (f = 0)
      inRe[0] = spec[reChanOffset + t] ?? 0;
      inIm[0] = 0;

      for (let f = 1; f < MDX_DIM_F; f++) {
        const ftIdx = f * frames + t;
        const re = spec[reChanOffset + ftIdx] ?? 0;
        const im = spec[imChanOffset + ftIdx] ?? 0;
        inRe[f] = re;
        inIm[f] = -im;
        const mirror = MDX_N_FFT - f;
        inRe[mirror] = re;
        inIm[mirror] = im;
      }

      fft7680(inRe, inIm, outRe, outIm, SHARED_SCRATCH);

      const frameStart = t * MDX_HOP_LENGTH;
      for (let n = 0; n < MDX_N_FFT; n++) {
        const sample = (outRe[n] ?? 0) * invN * (HANN_WINDOW[n] ?? 0);
        padded[frameStart + n] = (padded[frameStart + n] ?? 0) + sample;
      }
    }

    for (let i = 0; i < windowSamples; i++) {
      const idx = MDX_TRIM + i;
      const denom = winSqSum[idx] ?? 1;
      outChannel[i] = denom > 1e-8 ? (padded[idx] ?? 0) / denom : 0;
    }
  }

  return { left, right };
}

/**
 * Catmull-Rom cubic Hermite resampler for single-channel audio.
 * Preserves high-frequency clarity when converting browser `48000 Hz` <-> MDX `44100 Hz`.
 */
export function resampleChannelCubic(
  src: Float32Array,
  fromRate: number,
  toRate: number,
  targetLength?: number,
): Float32Array {
  if (src.length === 0 || fromRate <= 0 || toRate <= 0) {
    return new Float32Array(targetLength ?? 0);
  }
  const outLen = targetLength ?? Math.max(1, Math.round((src.length * toRate) / fromRate));
  if (fromRate === toRate && outLen === src.length) {
    return src.slice();
  }

  const out = new Float32Array(outLen);
  const ratio = fromRate / toRate;
  const lastIdx = src.length - 1;

  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i1 = Math.floor(pos);
    const t = pos - i1;

    const i0 = Math.max(0, Math.min(lastIdx, i1 - 1));
    const c1 = Math.max(0, Math.min(lastIdx, i1));
    const i2 = Math.max(0, Math.min(lastIdx, i1 + 1));
    const i3 = Math.max(0, Math.min(lastIdx, i1 + 2));

    const y0 = src[i0] ?? 0;
    const y1 = src[c1] ?? 0;
    const y2 = src[i2] ?? 0;
    const y3 = src[i3] ?? 0;

    // Catmull-Rom spline coefficients
    const a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
    const a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    const a2 = -0.5 * y0 + 0.5 * y2;
    const a3 = y1;

    out[i] = ((a0 * t + a1) * t + a2) * t + a3;
  }

  return out;
}

/**
 * Resample stereo audio buffers between sample rates (no-op copy when rates and length match).
 */
export function resampleStereo(
  left: Float32Array,
  right: Float32Array,
  fromRate: number,
  toRate: number,
  targetLength?: number,
): { readonly left: Float32Array; readonly right: Float32Array } {
  return {
    left: resampleChannelCubic(left, fromRate, toRate, targetLength),
    right: resampleChannelCubic(right, fromRate, toRate, targetLength),
  };
}

/**
 * Symmetric Hann window (`np.hanning(length)`) used by `mdx_separator.py` for segment blending.
 */
function createSymmetricHann(length: number): Float32Array {
  const win = new Float32Array(length);
  if (length <= 1) {
    win.fill(1);
    return win;
  }
  const factor = (2 * Math.PI) / (length - 1);
  for (let i = 0; i < length; i++) {
    win[i] = 0.5 * (1 - Math.cos(factor * i));
  }
  return win;
}

/**
 * Multi-window overlap-add segmenter matching `mdx_separator.py:353-433`.
 *
 * Pads the arbitrary-length stereo `44.1 kHz` mix with `MDX_TRIM` (`3840`) zero samples
 * at both edges, slides `windowSamples` (default `261,120`) windows with `overlap` (default `0.25`),
 * applies symmetric Hann crossfading + divider normalization, and returns the exact-length
 * separated stereo vocal stem (scaled by `compensate`).
 */
export async function runMdxSegmented(
  left44k: Float32Array,
  right44k: Float32Array,
  runSegment: (
    segLeft: Float32Array,
    segRight: Float32Array,
  ) => Promise<{ readonly left: Float32Array; readonly right: Float32Array }>,
  overlap: number = MDX_DEFAULT_OVERLAP,
  compensate: number = MDX_COMPENSATE,
  windowSamples: number = MDX_CHUNK_SIZE,
  /** Windows to have under way at once, so the CPU can prepare one while the GPU runs another. */
  maxInFlight: number = 1,
): Promise<{ readonly left: Float32Array; readonly right: Float32Array }> {
  const mixLen = Math.min(left44k.length, right44k.length);
  if (mixLen === 0) {
    return { left: new Float32Array(0), right: new Float32Array(0) };
  }

  const paddedTotal = MDX_TRIM + mixLen + MDX_TRIM;
  const mixL = new Float32Array(paddedTotal);
  const mixR = new Float32Array(paddedTotal);
  mixL.set(left44k.subarray(0, mixLen), MDX_TRIM);
  mixR.set(right44k.subarray(0, mixLen), MDX_TRIM);

  // Fast single-segment path when the entire padded clip fits inside one MDX window.
  if (paddedTotal <= windowSamples) {
    const segL = new Float32Array(windowSamples);
    const segR = new Float32Array(windowSamples);
    segL.set(mixL, 0);
    segR.set(mixR, 0);
    const out = await runSegment(segL, segR);

    const vocL = new Float32Array(mixLen);
    const vocR = new Float32Array(mixLen);
    for (let i = 0; i < mixLen; i++) {
      vocL[i] = (out.left[MDX_TRIM + i] ?? 0) * compensate;
      vocR[i] = (out.right[MDX_TRIM + i] ?? 0) * compensate;
    }
    return { left: vocL, right: vocR };
  }

  const step = Math.max(1, Math.floor((1 - overlap) * windowSamples));
  const resultL = new Float32Array(paddedTotal);
  const resultR = new Float32Array(paddedTotal);
  const divider = new Float32Array(paddedTotal);
  const fullWindow = createSymmetricHann(windowSamples);

  // Build exact start offsets so every interior sample is covered by full windows
  // with zero wasted ONNX passes on trailing zero padding.
  const starts: number[] = [];
  for (let start = 0; start + windowSamples < paddedTotal; start += step) {
    starts.push(start);
  }
  const lastStart = paddedTotal - windowSamples;
  if (starts.length === 0 || starts[starts.length - 1] !== lastStart) {
    starts.push(lastStart);
  }

  const inFlight: { readonly start: number; readonly result: ReturnType<typeof runSegment> }[] = [];
  const collectOldest = async (): Promise<void> => {
    const oldest = inFlight.shift();
    if (!oldest) return;
    const { start } = oldest;
    const out = await oldest.result;
    for (let j = 0; j < windowSamples; j++) {
      const w = fullWindow[j] ?? 1;
      const dst = start + j;
      resultL[dst] = (resultL[dst] ?? 0) + (out.left[j] ?? 0) * w;
      resultR[dst] = (resultR[dst] ?? 0) + (out.right[j] ?? 0) * w;
      divider[dst] = (divider[dst] ?? 0) + w;
    }
  };
  for (const start of starts) {
    const segL = mixL.subarray(start, start + windowSamples);
    const segR = mixR.subarray(start, start + windowSamples);
    const result = runSegment(segL, segR);
    // If an earlier window fails first, this one's failure has nobody waiting for it.
    result.catch(() => undefined);
    inFlight.push({ start, result });
    if (inFlight.length >= maxInFlight) await collectOldest();
  }
  while (inFlight.length > 0) await collectOldest();

  const vocL = new Float32Array(mixLen);
  const vocR = new Float32Array(mixLen);
  for (let i = 0; i < mixLen; i++) {
    const idx = MDX_TRIM + i;
    const d = divider[idx] ?? 0;
    if (d > 1e-8) {
      vocL[i] = ((resultL[idx] ?? 0) / d) * compensate;
      vocR[i] = ((resultR[idx] ?? 0) / d) * compensate;
    }
  }

  return { left: vocL, right: vocR };
}
