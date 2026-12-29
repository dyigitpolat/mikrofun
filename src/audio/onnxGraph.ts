/**
 * Minimal reader for ONNX model files: just the operations and float weights, straight from the
 * protobuf bytes. Lets `GpuUnet` run a model without loading ONNX Runtime.
 */

export interface OnnxTensor {
  readonly dims: readonly number[];
  readonly data: Float32Array;
}

export interface OnnxNode {
  readonly op: string;
  readonly inputs: readonly string[];
  readonly outputs: readonly string[];
  /** Integer attributes such as `strides`, `pads`, and `perm`. */
  readonly ints: ReadonlyMap<string, readonly number[]>;
  readonly epsilon: number;
}

export interface OnnxGraph {
  readonly nodes: readonly OnnxNode[];
  readonly weights: ReadonlyMap<string, OnnxTensor>;
  readonly input: string;
  readonly output: string;
}

const DATA_TYPE_FLOAT = 1;
const WIRE_VARINT = 0;
const WIRE_64BIT = 1;
const WIRE_BYTES = 2;
const WIRE_32BIT = 5;

/** One protobuf field: `value` for numbers, `[start, end)` for nested bytes. */
interface Field {
  readonly id: number;
  readonly wire: number;
  readonly value: number;
  readonly start: number;
  readonly end: number;
}

class ProtoReader {
  private readonly view: DataView;

  constructor(readonly bytes: Uint8Array) {
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }

  *fields(start: number, end: number): Generator<Field> {
    let at = start;
    const varint = (): number => {
      let value = 0;
      let scale = 1;
      for (;;) {
        const byte = this.bytes[at++];
        if (byte === undefined) throw new Error('Truncated model file.');
        value += (byte & 0x7f) * scale;
        if (byte < 0x80) return value;
        scale *= 128;
      }
    };
    while (at < end) {
      const tag = varint();
      const id = Math.floor(tag / 8);
      const wire = tag % 8;
      if (wire === WIRE_VARINT) {
        yield { id, wire, value: varint(), start: at, end: at };
      } else if (wire === WIRE_32BIT) {
        yield { id, wire, value: this.view.getFloat32(at, true), start: at, end: at + 4 };
        at += 4;
      } else if (wire === WIRE_64BIT) {
        at += 8;
      } else if (wire === WIRE_BYTES) {
        const length = varint();
        yield { id, wire, value: 0, start: at, end: at + length };
        at += length;
      } else {
        throw new Error('Unsupported model file encoding.');
      }
    }
  }

  text(field: Field): string {
    return new TextDecoder().decode(this.bytes.subarray(field.start, field.end));
  }

  /** Repeated integers arrive either one per field or packed together. */
  integers(field: Field): number[] {
    if (field.wire === WIRE_VARINT) return [field.value];
    const values: number[] = [];
    let value = 0;
    let scale = 1;
    for (let at = field.start; at < field.end; at++) {
      const byte = this.bytes[at] ?? 0;
      value += (byte & 0x7f) * scale;
      scale *= 128;
      if (byte < 0x80) {
        values.push(value);
        value = 0;
        scale = 1;
      }
    }
    return values;
  }
}

export function readOnnxGraph(bytes: Uint8Array): OnnxGraph {
  const reader = new ProtoReader(bytes);
  const nodes: OnnxNode[] = [];
  const weights = new Map<string, OnnxTensor>();
  const inputs: string[] = [];
  const outputs: string[] = [];

  for (const top of reader.fields(0, bytes.length)) {
    if (top.id !== 7) continue; // ModelProto.graph
    for (const field of reader.fields(top.start, top.end)) {
      if (field.id === 1) nodes.push(readNode(reader, field));
      else if (field.id === 5) readWeight(reader, field, weights);
      else if (field.id === 11) inputs.push(readValueName(reader, field));
      else if (field.id === 12) outputs.push(readValueName(reader, field));
    }
  }

  const input = inputs.find((name) => !weights.has(name));
  const output = outputs[0];
  if (!input || !output) {
    throw new Error('Model file has no input or output.');
  }
  return { nodes, weights, input, output };
}

function readValueName(reader: ProtoReader, value: Field): string {
  for (const field of reader.fields(value.start, value.end)) {
    if (field.id === 1) return reader.text(field);
  }
  return '';
}

function readNode(reader: ProtoReader, node: Field): OnnxNode {
  const inputs: string[] = [];
  const outputs: string[] = [];
  const ints = new Map<string, readonly number[]>();
  let op = '';
  let epsilon = 1e-5;
  for (const field of reader.fields(node.start, node.end)) {
    if (field.id === 1) inputs.push(reader.text(field));
    else if (field.id === 2) outputs.push(reader.text(field));
    else if (field.id === 4) op = reader.text(field);
    else if (field.id === 5) {
      let name = '';
      const values: number[] = [];
      let float: number | null = null;
      for (const attr of reader.fields(field.start, field.end)) {
        if (attr.id === 1) name = reader.text(attr);
        else if (attr.id === 2) float = attr.value;
        else if (attr.id === 3 || attr.id === 8) values.push(...reader.integers(attr));
      }
      if (name === 'epsilon' && float !== null) epsilon = float;
      else if (values.length > 0) ints.set(name, values);
    }
  }
  return { op, inputs, outputs, ints, epsilon };
}

function readWeight(reader: ProtoReader, tensor: Field, weights: Map<string, OnnxTensor>): void {
  const dims: number[] = [];
  let name = '';
  let type = 0;
  let raw: Field | null = null;
  for (const field of reader.fields(tensor.start, tensor.end)) {
    if (field.id === 1) dims.push(...reader.integers(field));
    else if (field.id === 2) type = field.value;
    else if (field.id === 8) name = reader.text(field);
    else if (field.id === 9) raw = field;
  }
  if (type !== DATA_TYPE_FLOAT || !raw) {
    return; // Only float weights are used; anything else is reported when a node needs it.
  }
  // Float32Array needs 4-byte alignment, which the file does not guarantee.
  const at = reader.bytes.byteOffset + raw.start;
  const data =
    at % 4 === 0
      ? new Float32Array(reader.bytes.buffer, at, (raw.end - raw.start) / 4)
      : new Float32Array(reader.bytes.slice(raw.start, raw.end).buffer);
  weights.set(name, { dims, data });
}
