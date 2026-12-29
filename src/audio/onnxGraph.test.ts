/** Unit tests for the minimal ONNX reader, against hand-encoded protobuf. */

import { describe, expect, it } from 'vitest';
import { readOnnxGraph } from './onnxGraph';

const varint = (value: number): number[] =>
  value < 0x80 ? [value] : [(value & 0x7f) | 0x80, ...varint(value >>> 7)];
const bytes = (id: number, content: readonly number[]): number[] => [
  ...varint(id * 8 + 2),
  ...varint(content.length),
  ...content,
];
const text = (id: number, value: string): number[] => bytes(id, [...new TextEncoder().encode(value)]);
const int = (id: number, value: number): number[] => [...varint(id * 8), ...varint(value)];
const float = (value: number): number[] => [...new Uint8Array(new Float32Array([value]).buffer)];

function weight(name: string, dims: readonly number[], values: readonly number[], packedDims = false): number[] {
  return bytes(5, [
    ...(packedDims ? bytes(1, dims.flatMap(varint)) : dims.flatMap((d) => int(1, d))),
    ...int(2, 1),
    ...text(8, name),
    ...bytes(9, values.flatMap(float)),
  ]);
}

describe('readOnnxGraph', () => {
  const node = bytes(1, [
    ...text(1, 'x'),
    ...text(1, 'w'),
    ...text(2, 'y'),
    ...text(4, 'Conv'),
    ...bytes(5, [...text(1, 'strides'), ...int(8, 2), ...int(8, 2)]),
    ...bytes(5, [...text(1, 'pads'), ...bytes(8, [1, 1, 1, 1])]),
    ...bytes(5, [...text(1, 'epsilon'), ...varint(2 * 8 + 5), ...float(0.25)]),
  ]);

  it.each([0, 1, 2, 3])('reads nodes, weights, and names with %i bytes of misalignment', (shift) => {
    const model = [
      ...int(1, 7),
      ...text(2, 'x'.repeat(shift)),
      ...bytes(7, [
        ...node,
        ...weight('w', [300, 1], [1.5, -2.25]),
        ...weight('p', [2, 300], [0.5], true),
        ...bytes(11, text(1, 'w')),
        ...bytes(11, text(1, 'x')),
        ...bytes(12, text(1, 'y')),
      ]),
    ];
    const graph = readOnnxGraph(new Uint8Array(model));
    expect(graph.input).toBe('x');
    expect(graph.output).toBe('y');
    expect(graph.nodes).toHaveLength(1);
    expect(graph.nodes[0]).toMatchObject({ op: 'Conv', inputs: ['x', 'w'], outputs: ['y'], epsilon: 0.25 });
    expect(graph.nodes[0]?.ints.get('strides')).toEqual([2, 2]);
    expect(graph.nodes[0]?.ints.get('pads')).toEqual([1, 1, 1, 1]);
    expect(graph.weights.get('w')).toEqual({ dims: [300, 1], data: new Float32Array([1.5, -2.25]) });
    expect(graph.weights.get('p')?.dims).toEqual([2, 300]);
  });

  it('refuses files that are not a usable model', () => {
    expect(() => readOnnxGraph(new Uint8Array(bytes(7, node)))).toThrow(/no input or output/);
    expect(() => readOnnxGraph(new Uint8Array([7 * 8 + 3]))).toThrow(/Unsupported model file/);
    expect(() => readOnnxGraph(new Uint8Array([0x80]))).toThrow(/Truncated/);
  });
});
