/**
 * WGSL generators for `GpuUnet`. Every tensor is stored as `[channels / 4][height][width]` of
 * `vec4`, so one load brings four channels. Sizes are baked in as constants, and each invocation
 * computes a small tile of outputs so that neighbouring pixels share their loads.
 */

/** Height, width, and channels (in groups of four) of a stored tensor. */
export interface TensorShape {
  readonly slices: number;
  readonly height: number;
  readonly width: number;
}

export interface ShaderPlan {
  readonly code: string;
  readonly workgroups: readonly [number, number, number];
}

const range = (n: number): number[] => Array.from({ length: n }, (_, i) => i);

function header(half: boolean, bindings: readonly string[]): string {
  const declarations = bindings.map((name, i) => {
    const access = name === 'dst' ? 'read_write' : 'read';
    return `@group(0) @binding(${i}) var<storage, ${access}> ${name}: array<V>;`;
  });
  return `${half ? 'enable f16;\nalias F = f16;' : 'alias F = f32;'}\nalias V = vec4<F>;\n${declarations.join('\n')}\n`;
}

/** Split a grid of invocations into workgroups. */
function workgroups(x: number, y: number, z: number): { size: string; counts: [number, number, number] } {
  const sizeX = Math.min(16, x);
  const sizeY = Math.min(4, y);
  return {
    size: `@workgroup_size(${sizeX}, ${sizeY}, 1)`,
    counts: [Math.ceil(x / sizeX), Math.ceil(y / sizeY), z],
  };
}

/**
 * 2D convolution. `wt` holds `[out][in][ky][kx]` groups of four `vec4` columns, `bias` one `vec4`
 * per output slice. Each invocation computes four neighbouring outputs, which share their weights
 * and most of their inputs.
 */
export function convShader(
  half: boolean,
  input: TensorShape,
  output: TensorShape,
  kernel: number,
  stride: number,
  pad: number,
  relu: boolean,
): ShaderPlan {
  const cols = 4;
  const inCols = (cols - 1) * stride + kernel;
  const { size, counts } = workgroups(Math.ceil(output.width / cols), output.height, output.slices);
  const xs = range(inCols);

  // Pixels outside the image count as zero. Reading a clamped index and scaling by 0 or 1 avoids
  // branching in the inner loop; without padding every read is inside already.
  const column = (c: number): string => (pad === 0 ? `u32(x + ${c})` : `u32(clamp(x + ${c}, 0, ${input.width - 1}))`);
  const columnMask = (c: number): string =>
    `F(select(0.0, 1.0, x + ${c} >= 0 && x + ${c} < ${input.width}))`;
  const masked = (c: number): string => (pad === 0 ? '' : ` * m${c}`);

  return {
    workgroups: counts,
    code: `${header(half, ['src', 'dst', 'wt', 'bias'])}
@compute ${size}
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let ox = id.x * ${cols}u;
  if (ox >= ${output.width}u || id.y >= ${output.height}u || id.z >= ${output.slices}u) { return; }
  let x = i32(ox) * ${stride} - ${pad};
  ${xs.map((c) => `let x${c} = ${column(c)};`).join(' ')}
  ${pad === 0 ? '' : xs.map((c) => `let m${c} = ${columnMask(c)};`).join(' ')}
  var a = array<V, ${cols}>(${range(cols).map(() => 'bias[id.z]').join(', ')});
  for (var ky = 0; ky < ${kernel}; ky++) {
    let y = i32(id.y) * ${stride} - ${pad} + ky;
    if (y < 0 || y >= ${input.height}) { continue; }
    for (var s = 0u; s < ${input.slices}u; s++) {
      let row = (s * ${input.height}u + u32(y)) * ${input.width}u;
      let w = ((id.z * ${input.slices}u + s) * ${kernel}u + u32(ky)) * ${kernel * 4}u;
      ${xs.map((c) => `let p${c} = src[row + x${c}]${masked(c)};`).join(' ')}
      ${range(kernel)
        .map((kx) => {
          const weights = `let k${kx} = mat4x4<F>(${range(4).map((i) => `wt[w + ${kx * 4 + i}u]`).join(', ')});`;
          return [weights, ...range(cols).map((c) => `a[${c}] += k${kx} * p${c * stride + kx};`)].join(' ');
        })
        .join('\n      ')}
    }
  }
  let o = (id.z * ${output.height}u + id.y) * ${output.width}u + ox;
  ${range(cols)
    .map((c) => `dst[o + ${c}u] = ${relu ? `max(a[${c}], V(0))` : `a[${c}]`};`)
    .join('\n  ')}
}
`,
  };
}

/** 2x2 transposed convolution with stride 2: every input pixel becomes its own 2x2 block. */
export function upsampleShader(half: boolean, input: TensorShape, output: TensorShape, relu: boolean): ShaderPlan {
  const { size, counts } = workgroups(input.width, input.height, output.slices);
  return {
    workgroups: counts,
    code: `${header(half, ['src', 'dst', 'wt', 'bias'])}
@compute ${size}
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= ${input.width}u || id.y >= ${input.height}u || id.z >= ${output.slices}u) { return; }
  let b = bias[id.z];
  ${range(4).map((k) => `var a${k} = b;`).join(' ')}
  for (var s = 0u; s < ${input.slices}u; s++) {
    let w = (id.z * ${input.slices}u + s) * 16u;
    let v = src[(s * ${input.height}u + id.y) * ${input.width}u + id.x];
    ${range(4)
      .map((k) => `a${k} += mat4x4<F>(${range(4).map((i) => `wt[w + ${k * 4 + i}u]`).join(', ')}) * v;`)
      .join('\n    ')}
  }
  let o = (id.z * ${output.height}u + id.y * 2u) * ${output.width}u + id.x * 2u;
  ${range(4)
    .map((k) => `dst[o + ${(k >> 1) * output.width + (k & 1)}u] = ${relu ? `max(a${k}, V(0))` : `a${k}`};`)
    .join('\n  ')}
}
`,
  };
}

/**
 * Linear layer along the width (frequency) axis, shared by all channels and rows, followed by a
 * per-channel scale and offset. `wt` holds `[out / 4][in]`, each `vec4` covering four outputs.
 * Sums run over up to 3072 terms, so they are kept in 32-bit even when storage is 16-bit.
 */
export function widthLinearShader(half: boolean, input: TensorShape, outWidth: number, relu: boolean): ShaderPlan {
  const rows = input.height % 4 === 0 ? 4 : input.height % 2 === 0 ? 2 : 1;
  const { size, counts } = workgroups(outWidth / 4, input.height / rows, input.slices);
  const tiles = range(rows).flatMap((r) => range(4).map((c) => ({ r, c })));
  return {
    workgroups: counts,
    code: `${header(half, ['src', 'dst', 'wt', 'bias'])}
@compute ${size}
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= ${outWidth / 4}u || id.y >= ${input.height / rows}u || id.z >= ${input.slices}u) { return; }
  let row = id.z * ${input.height}u + id.y * ${rows}u;
  let i = row * ${input.width}u;
  let w = id.x * ${input.width}u;
  ${tiles.map(({ r, c }) => `var a${r}${c} = vec4<f32>(0);`).join(' ')}
  for (var f = 0u; f < ${input.width}u; f++) {
    let k = wt[w + f];
    ${range(rows).map((r) => `let v${r} = src[i + ${r * input.width}u + f];`).join(' ')}
    ${tiles.map(({ r, c }) => `a${r}${c} += vec4<f32>(v${r} * k[${c}]);`).join('\n    ')}
  }
  let scale = vec4<f32>(bias[id.z * 2u]);
  let offset = vec4<f32>(bias[id.z * 2u + 1u]);
  let o = row * ${outWidth}u + id.x * 4u;
  ${tiles
    .map(({ r, c }) => {
      const value = `a${r}${c} * scale + offset`;
      return `dst[o + ${r * outWidth + c}u] = V(${relu ? `max(${value}, vec4<f32>(0))` : value});`;
    })
    .join('\n  ')}
}
`,
  };
}

/** Element-by-element sum or product of two tensors. */
export function elementwiseShader(half: boolean, shape: TensorShape, operator: '+' | '*'): ShaderPlan {
  const { size, counts } = workgroups(shape.width, shape.height, shape.slices);
  return {
    workgroups: counts,
    code: `${header(half, ['src', 'dst', 'other'])}
@compute ${size}
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= ${shape.width}u || id.y >= ${shape.height}u || id.z >= ${shape.slices}u) { return; }
  let i = (id.z * ${shape.height}u + id.y) * ${shape.width}u + id.x;
  dst[i] = src[i] ${operator} other[i];
}
`,
  };
}
