/**
 * Runs the MDX vocal model on the GPU without ONNX Runtime.
 *
 * ONNX Runtime's WebGPU build needs a ~29 MB WebAssembly module that Safari cannot compile without
 * exhausting an iPhone's memory (https://bugs.webkit.org/show_bug.cgi?id=304810). The model itself
 * only uses convolutions, linear layers, and element-wise steps, so this engine reads the model
 * file directly and runs those as plain compute shaders, in 16-bit math where the GPU offers it.
 *
 * Batch normalisation and ReLU are folded into the layer before them, and the model's two axis
 * swaps cancel out by feeding the spectrogram in already swapped, as `[time][frequency]`.
 */

import {
  convShader,
  elementwiseShader,
  upsampleShader,
  widthLinearShader,
  type ShaderPlan,
  type TensorShape,
} from './gpuShaders';
import { readOnnxGraph, type OnnxGraph, type OnnxNode, type OnnxTensor } from './onnxGraph';

/** Dispatches per command buffer: short enough that the screen keeps updating in between. */
const DISPATCHES_PER_SUBMIT = 6;

interface GpuTensor {
  readonly shape: TensorShape;
  readonly buffer: GPUBuffer;
}

interface Step {
  readonly pipeline: Promise<GPUComputePipeline>;
  readonly plan: ShaderPlan;
  readonly buffers: readonly GPUBuffer[];
}

interface ReadyStep {
  readonly pipeline: GPUComputePipeline;
  readonly bindGroup: GPUBindGroup;
  readonly workgroups: readonly [number, number, number];
}

/** Typed view constructor for the GPU's number format (`Float16Array` is newer than our TS lib). */
interface FloatArrayConstructor {
  readonly BYTES_PER_ELEMENT: number;
  new (length: number): FloatArray;
  new (buffer: ArrayBuffer): FloatArray;
}
type FloatArray = Pick<Float32Array, 'length' | 'set'> & ArrayBufferView & { [index: number]: number };

export class GpuUnet {
  private failure: Error | null = null;
  /** Readback buffers not in use; runs may overlap, and each needs its own. */
  private readonly idleStaging: GPUBuffer[] = [];

  private constructor(
    private readonly device: GPUDevice,
    private readonly numbers: FloatArrayConstructor,
    private readonly bins: number,
    private readonly frames: number,
    private readonly input: GPUBuffer,
    private readonly output: GPUBuffer,
    private readonly steps: readonly ReadyStep[],
  ) {
    void device.lost.then((info) => {
      this.failure ??= new Error(`GPU stopped: ${info.message || info.reason}`);
    });
    device.addEventListener('uncapturederror', (event) => {
      this.failure ??= new Error(event.error.message);
    });
  }

  /** Load a model for windows of `frames` time steps by `bins` frequencies. */
  static async create(
    modelBytes: Uint8Array,
    bins: number,
    frames: number,
    options: { readonly allowHalf?: boolean } = {},
  ): Promise<GpuUnet> {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('No GPU available.');
    }
    const Half = (globalThis as { Float16Array?: FloatArrayConstructor }).Float16Array;
    const half = (options.allowHalf ?? true) && Half !== undefined && adapter.features.has('shader-f16');
    const device = await adapter.requestDevice({
      requiredFeatures: half ? ['shader-f16'] : [],
      requiredLimits: {
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      },
    });

    try {
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
      const builder = new UnetBuilder(device, half ? Half : (Float32Array as FloatArrayConstructor), half);
      const network = builder.build(readOnnxGraph(modelBytes), bins, frames);
      const steps = await builder.finish();
      const errors = [await device.popErrorScope(), await device.popErrorScope()];
      const problem = errors.find((error) => error !== null);
      if (problem) {
        throw new Error(problem.message);
      }
      return new GpuUnet(device, builder.numbers, bins, frames, network.input, network.output, steps);
    } catch (error) {
      device.destroy();
      throw error;
    }
  }

  /**
   * Run one window. Input and output are `[4][bins][frames]`, as ONNX Runtime would take them.
   * The next window may be submitted before this one finishes; the GPU works through them in order.
   */
  async run(spectrogram: Float32Array): Promise<Float32Array> {
    const { device, bins, frames } = this;
    const plane = bins * frames;
    const packed = new this.numbers(plane * 4);
    for (let channel = 0; channel < 4; channel++) {
      for (let f = 0; f < bins; f++) {
        const from = (channel * bins + f) * frames;
        for (let t = 0; t < frames; t++) {
          packed[(t * bins + f) * 4 + channel] = spectrogram[from + t] ?? 0;
        }
      }
    }
    device.queue.writeBuffer(this.input, 0, packed.buffer as ArrayBuffer);

    for (let at = 0; at < this.steps.length; at += DISPATCHES_PER_SUBMIT) {
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (const step of this.steps.slice(at, at + DISPATCHES_PER_SUBMIT)) {
        pass.setPipeline(step.pipeline);
        pass.setBindGroup(0, step.bindGroup);
        pass.dispatchWorkgroups(...step.workgroups);
      }
      pass.end();
      device.queue.submit([encoder.finish()]);
    }
    const staging =
      this.idleStaging.pop() ??
      device.createBuffer({
        size: this.output.size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.output, 0, staging, 0, this.output.size);
    device.queue.submit([encoder.finish()]);

    await staging.mapAsync(GPUMapMode.READ);
    if (this.failure) {
      throw this.failure;
    }
    const raw = new this.numbers(staging.getMappedRange());
    const result = new Float32Array(plane * 4);
    let checksum = 0;
    for (let channel = 0; channel < 4; channel++) {
      for (let f = 0; f < bins; f++) {
        const to = (channel * bins + f) * frames;
        for (let t = 0; t < frames; t++) {
          const value = raw[(t * bins + f) * 4 + channel] ?? 0;
          result[to + t] = value;
          checksum += value;
        }
      }
    }
    staging.unmap();
    this.idleStaging.push(staging);
    if (!Number.isFinite(checksum)) {
      throw new Error('GPU produced invalid numbers.');
    }
    return result;
  }

  destroy(): void {
    this.failure ??= new Error('GPU model was unloaded.');
    this.device.destroy();
  }
}

/** Translates the model graph into GPU buffers and compute steps. */
class UnetBuilder {
  private readonly steps: Step[] = [];
  private readonly pipelines = new Map<string, Promise<GPUComputePipeline>>();
  /** Buffers whose tensor is no longer needed, by size, ready for the next layer. */
  private readonly idle = new Map<number, GPUBuffer[]>();

  constructor(
    private readonly device: GPUDevice,
    readonly numbers: FloatArrayConstructor,
    private readonly half: boolean,
  ) {}

  build(graph: OnnxGraph, bins: number, frames: number): { input: GPUBuffer; output: GPUBuffer } {
    const tensors = new Map<string, GpuTensor>();
    const remainingUses = new Map<string, number>([[graph.output, 1]]);
    for (const node of graph.nodes) {
      for (const name of node.inputs) {
        remainingUses.set(name, (remainingUses.get(name) ?? 0) + 1);
      }
    }
    const input = this.allocate({ slices: 1, height: frames, width: bins });
    tensors.set(graph.input, input);
    let swapped = false;

    for (let at = 0; at < graph.nodes.length; at++) {
      const node = graph.nodes[at];
      if (!node) break;
      const source = lookUp(tensors, node.inputs[0]);

      if (node.op === 'Transpose') {
        const soleUse = remainingUses.get(node.inputs[0] ?? '') === 1;
        if (node.ints.get('perm')?.join() !== '0,1,3,2' || !soleUse) throw unsupported(node);
        swapped = !swapped;
        tensors.set(only(node.outputs), source);
        // The new name is the same storage, so it takes over the old name's place.
        remainingUses.set(node.inputs[0] ?? '', Number.POSITIVE_INFINITY);
        continue;
      }

      // Fold a directly following normalisation and ReLU into this layer.
      let result = only(node.outputs);
      let norm: ChannelNorm | null = null;
      let relu = false;
      for (;;) {
        const next = graph.nodes[at + 1];
        if (!next || next.inputs[0] !== result || remainingUses.get(result) !== 1 || relu) break;
        if (next.op === 'BatchNormalization' && !norm) norm = readNorm(next, graph.weights);
        else if (next.op === 'Relu') relu = true;
        else break;
        result = only(next.outputs);
        at += 1;
      }

      tensors.set(result, this.addLayer(node, source, tensors, graph.weights, norm, relu, swapped));

      for (const name of new Set(node.inputs)) {
        const uses = (remainingUses.get(name) ?? 0) - node.inputs.filter((n) => n === name).length;
        remainingUses.set(name, uses);
        const tensor = tensors.get(name);
        if (uses === 0 && tensor && tensor !== input) this.recycle(tensor.buffer);
      }
    }
    return { input: input.buffer, output: lookUp(tensors, graph.output).buffer };
  }

  async finish(): Promise<ReadyStep[]> {
    return Promise.all(
      this.steps.map(async ({ pipeline: pending, plan, buffers }) => {
        const pipeline = await pending;
        return {
          pipeline,
          workgroups: plan.workgroups,
          bindGroup: this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
          }),
        };
      }),
    );
  }

  private addLayer(
    node: OnnxNode,
    source: GpuTensor,
    tensors: ReadonlyMap<string, GpuTensor>,
    weights: ReadonlyMap<string, OnnxTensor>,
    norm: ChannelNorm | null,
    relu: boolean,
    swapped: boolean,
  ): GpuTensor {
    const { shape } = source;

    if (node.op === 'Add' || node.op === 'Mul') {
      const other = lookUp(tensors, node.inputs[1]);
      if (norm || relu || byteKey(other.shape) !== byteKey(shape)) throw unsupported(node);
      const target = this.allocate(shape);
      this.addStep(elementwiseShader(this.half, shape, node.op === 'Add' ? '+' : '*'), [
        source.buffer,
        target.buffer,
        other.buffer,
      ]);
      return target;
    }

    const weight = lookUp(weights, node.inputs[1]);
    if (node.op === 'MatMul') {
      const [inWidth = 0, outWidth = 0] = weight.dims;
      if (!swapped || inWidth !== shape.width || outWidth % 4 !== 0) throw unsupported(node);
      const target = this.allocate({ ...shape, width: outWidth });
      const packed = new this.numbers(inWidth * outWidth);
      for (let f = 0; f < inWidth; f++) {
        for (let o = 0; o < outWidth; o++) {
          packed[((o >> 2) * inWidth + f) * 4 + (o & 3)] = weight.data[f * outWidth + o] ?? 0;
        }
      }
      const channels = shape.slices * 4;
      const scaleAndOffset = new this.numbers(channels * 2);
      for (let c = 0; c < channels; c++) {
        const at = (c >> 2) * 8 + (c & 3);
        scaleAndOffset[at] = norm?.scale[c] ?? 1;
        scaleAndOffset[at + 4] = norm?.offset[c] ?? 0;
      }
      this.addStep(widthLinearShader(this.half, shape, outWidth, relu), [
        source.buffer,
        target.buffer,
        this.upload(packed),
        this.upload(scaleAndOffset),
      ]);
      return target;
    }

    const transposed = node.op === 'ConvTranspose';
    if (node.op !== 'Conv' && !transposed) throw unsupported(node);
    const [first = 0, second = 0, kernel = 0, kernelWidth = 0] = weight.dims;
    const [inChannels, outChannels] = transposed ? [first, second] : [second, first];
    const stride = node.ints.get('strides')?.[0] ?? 1;
    const pad = node.ints.get('pads')?.[0] ?? 0;
    const symmetric = [...(node.ints.get('strides') ?? [])].every((v) => v === stride)
      && [...(node.ints.get('pads') ?? [])].every((v) => v === pad)
      && [...(node.ints.get('dilations') ?? [])].every((v) => v === 1);
    if (
      kernel !== kernelWidth ||
      !symmetric ||
      (node.ints.get('group')?.[0] ?? 1) !== 1 ||
      inChannels !== shape.slices * 4 ||
      outChannels % 4 !== 0 ||
      // A kernel wider than one pixel is only right when the axes are the way we store them.
      (kernel > 1 && !swapped) ||
      (transposed && (kernel !== 2 || stride !== 2 || pad !== 0))
    ) {
      throw unsupported(node);
    }

    const resize = (size: number): number =>
      transposed ? size * 2 : Math.floor((size + 2 * pad - kernel) / stride) + 1;
    const target = this.allocate({
      slices: outChannels / 4,
      height: resize(shape.height),
      width: resize(shape.width),
    });

    const area = kernel * kernel;
    const packed = new this.numbers(inChannels * outChannels * area);
    const outerStride = transposed ? outChannels : inChannels;
    for (let o = 0; o < outChannels; o++) {
      const scale = norm?.scale[o] ?? 1;
      for (let i = 0; i < inChannels; i++) {
        const from = (transposed ? i * outerStride + o : o * outerStride + i) * area;
        const block = ((o >> 2) * shape.slices + (i >> 2)) * area;
        for (let k = 0; k < area; k++) {
          packed[((block + k) * 4 + (i & 3)) * 4 + (o & 3)] = (weight.data[from + k] ?? 0) * scale;
        }
      }
    }
    const bias = node.inputs[2] ? lookUp(weights, node.inputs[2]).data : null;
    const packedBias = new this.numbers(outChannels);
    for (let o = 0; o < outChannels; o++) {
      packedBias[o] = (bias?.[o] ?? 0) * (norm?.scale[o] ?? 1) + (norm?.offset[o] ?? 0);
    }
    this.addStep(
      transposed
        ? upsampleShader(this.half, shape, target.shape, relu)
        : convShader(this.half, shape, target.shape, kernel, stride, pad, relu),
      [source.buffer, target.buffer, this.upload(packed), this.upload(packedBias)],
    );
    return target;
  }

  private addStep(plan: ShaderPlan, buffers: readonly GPUBuffer[]): void {
    let pipeline = this.pipelines.get(plan.code);
    if (!pipeline) {
      const module = this.device.createShaderModule({ code: plan.code });
      pipeline = this.device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      // `finish()` reports the failure; this only stops it surfacing as an unhandled rejection.
      pipeline.catch(() => undefined);
      this.pipelines.set(plan.code, pipeline);
    }
    this.steps.push({ pipeline, plan, buffers });
  }

  private allocate(shape: TensorShape): GpuTensor {
    const size = shape.slices * shape.height * shape.width * 4 * this.numbers.BYTES_PER_ELEMENT;
    const buffer =
      this.idle.get(size)?.pop() ??
      this.device.createBuffer({
        size,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
    return { shape, buffer };
  }

  private recycle(buffer: GPUBuffer): void {
    this.idle.set(buffer.size, [...(this.idle.get(buffer.size) ?? []), buffer]);
  }

  private upload(data: FloatArray): GPUBuffer {
    const buffer = this.device.createBuffer({
      size: Math.ceil(data.byteLength / 16) * 16,
      usage: GPUBufferUsage.STORAGE,
      mappedAtCreation: true,
    });
    new this.numbers(buffer.getMappedRange()).set(data as unknown as ArrayLike<number>);
    buffer.unmap();
    return buffer;
  }
}

/** Batch normalisation at inference time is just a fixed scale and offset per channel. */
interface ChannelNorm {
  readonly scale: Float32Array;
  readonly offset: Float32Array;
}

function readNorm(node: OnnxNode, weights: ReadonlyMap<string, OnnxTensor>): ChannelNorm {
  const [gamma, beta, mean, variance] = [1, 2, 3, 4].map((i) => lookUp(weights, node.inputs[i]).data);
  if (!gamma || !beta || !mean || !variance) throw unsupported(node);
  const scale = gamma.map((g, c) => g / Math.sqrt((variance[c] ?? 0) + node.epsilon));
  const offset = beta.map((b, c) => b - (mean[c] ?? 0) * (scale[c] ?? 0));
  return { scale, offset };
}

function lookUp<T>(map: ReadonlyMap<string, T>, name: string | undefined): T {
  const found = name === undefined ? undefined : map.get(name);
  if (found === undefined) {
    throw new Error(`Model refers to missing data "${name ?? ''}".`);
  }
  return found;
}

function only(names: readonly string[]): string {
  const [name] = names;
  if (name === undefined || names.length !== 1) {
    throw new Error('Model layer has an unexpected number of results.');
  }
  return name;
}

const byteKey = ({ slices, height, width }: TensorShape): string => `${slices}x${height}x${width}`;

const unsupported = (node: OnnxNode): Error =>
  new Error(`The GPU engine cannot run this model's ${node.op} layer.`);
