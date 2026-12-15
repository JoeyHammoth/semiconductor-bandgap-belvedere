<script lang="ts">
  import { onMount } from 'svelte';

  interface Props {
    material: 'Si' | 'Ge';
    renderer?: 'detecting' | 'webgpu' | 'webgl2' | 'svg';
  }

  let { material, renderer = $bindable('detecting') }: Props = $props();

  const WIDTH = 320;
  const HEIGHT = 220;
  const FLOATS = 8; // x, y, r, g, b, localX, localY, isAtom

  let canvas = $state<HTMLCanvasElement | null>(null);
  let angle = $state(0.65);
  let svgVisible = $state(false);

  // Diamond cubic unit cell: FCC sites plus the four interior tetrahedral sites.
  const atoms: { position: [number, number, number]; sublattice: number }[] = [];
  for (let x = 0; x <= 1; x += 1) {
    for (let y = 0; y <= 1; y += 1) {
      for (let z = 0; z <= 1; z += 1) {
        atoms.push({ position: [x, y, z], sublattice: 0 });
      }
    }
  }
  const faceCentres: [number, number, number][] = [
    [0.5, 0.5, 0],
    [0.5, 0.5, 1],
    [0.5, 0, 0.5],
    [0.5, 1, 0.5],
    [0, 0.5, 0.5],
    [1, 0.5, 0.5],
  ];
  for (const position of faceCentres) atoms.push({ position, sublattice: 0 });
  for (const position of [
    [0.25, 0.25, 0.25],
    [0.25, 0.75, 0.75],
    [0.75, 0.25, 0.75],
    [0.75, 0.75, 0.25],
  ] as [number, number, number][]) {
    atoms.push({ position, sublattice: 1 });
  }
  const bonds: [number, number][] = [];
  for (let i = 0; i < atoms.length; i += 1) {
    for (let j = i + 1; j < atoms.length; j += 1) {
      const a = atoms[i].position;
      const b = atoms[j].position;
      const distance = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
      if (distance > 0.1 && distance < 0.45) bonds.push([i, j]);
    }
  }

  function project(
    position: [number, number, number],
    spin: number,
  ): { x: number; y: number; depth: number } {
    let [x, y, z] = position;
    x -= 0.5;
    y -= 0.5;
    z -= 0.5;
    const cosY = Math.cos(spin);
    const sinY = Math.sin(spin);
    const x1 = x * cosY - z * sinY;
    const z1 = x * sinY + z * cosY;
    const tilt = spin * 0.55;
    const cosX = Math.cos(tilt);
    const sinX = Math.sin(tilt);
    const y1 = y * cosX - z1 * sinX;
    const z2 = y * sinX + z1 * cosX;
    const perspective = 2.4 / (z2 + 3.0);
    return {
      x: WIDTH / 2 + x1 * perspective * 175,
      y: HEIGHT / 2 - y1 * perspective * 175,
      depth: z2,
    };
  }

  function buildGeometry(spin: number): Float32Array {
    const values: number[] = [];
    const projected = atoms.map((atom) => project(atom.position, spin));
    const bondColour = [0.42, 0.48, 0.58];
    for (const [from, to] of bonds) {
      const a = projected[from];
      const b = projected[to];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const length = Math.hypot(dx, dy) || 1;
      const nx = (-dy / length) * 1.3;
      const ny = (dx / length) * 1.3;
      const corners: [number, number][] = [
        [a.x + nx, a.y + ny],
        [a.x - nx, a.y - ny],
        [b.x - nx, b.y - ny],
        [b.x + nx, b.y + ny],
      ];
      for (const index of [0, 1, 2, 0, 2, 3]) {
        const [x, y] = corners[index];
        values.push(x, y, bondColour[0], bondColour[1], bondColour[2], 0, 0, 0);
      }
    }
    atoms.forEach((atom, index) => {
      const point = projected[index];
      const colour = atom.sublattice === 1 ? [0.98, 0.66, 0.32] : [0.63, 0.73, 0.86];
      const radius = 5.2 + point.depth * 1.6;
      const quad: [number, number][] = [
        [-1, -1],
        [1, -1],
        [1, 1],
        [-1, -1],
        [1, 1],
        [-1, 1],
      ];
      for (const [lx, ly] of quad) {
        values.push(
          point.x + lx * radius,
          point.y + ly * radius,
          colour[0],
          colour[1],
          colour[2],
          lx,
          ly,
          1,
        );
      }
    });
    return new Float32Array(values);
  }

  const svgAtoms = $derived(
    atoms.map((atom) => {
      const point = project(atom.position, angle);
      return {
        x: point.x,
        y: point.y,
        r: 4.4 + point.depth * 1.4,
        sublattice: atom.sublattice,
        depth: point.depth,
      };
    }),
  );
  const svgBonds = $derived(
    bonds.map(([from, to]) => {
      const a = project(atoms[from].position, angle);
      const b = project(atoms[to].position, angle);
      return { x1: a.x, y1: a.y, x2: b.x, y2: b.y };
    }),
  );

  let raf = 0;
  let disposed = false;
  let drawFrame: ((spin: number) => void) | null = null;

  async function initWebGpu(context: any): Promise<boolean> {
    const gpu = (navigator as any).gpu;
    if (!gpu) return false;
    try {
      const adapter = await gpu.requestAdapter();
      if (!adapter) return false;
      const device = await adapter.requestDevice();
      const usage = (
        globalThis as {
          GPUBufferUsage?: { VERTEX: number; COPY_DST: number };
        }
      ).GPUBufferUsage;
      if (!usage) return false;
      const format = gpu.getPreferredCanvasFormat();
      const module = device.createShaderModule({
        code: `
struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec3<f32>,
  @location(1) local: vec2<f32>,
  @location(2) atom: f32,
};
@vertex
fn vs(
  @location(0) pos: vec2<f32>,
  @location(1) color: vec3<f32>,
  @location(2) local: vec2<f32>,
  @location(3) atom: f32,
) -> VSOut {
  var out: VSOut;
  out.pos = vec4<f32>(pos.x / 320.0 * 2.0 - 1.0, 1.0 - pos.y / 220.0 * 2.0, 0.0, 1.0);
  out.color = color;
  out.local = local;
  out.atom = atom;
  return out;
}
@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
  if (in.atom > 0.5) {
    if (dot(in.local, in.local) > 1.0) {
      discard;
    }
    let shade = 0.72 + 0.28 * (1.0 - in.local.y * 0.5);
    return vec4<f32>(in.color * shade, 1.0);
  }
  return vec4<f32>(in.color, 1.0);
}`,
      });
      const pipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: {
          module,
          entryPoint: 'vs',
          buffers: [
            {
              arrayStride: FLOATS * 4,
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x2' },
                { shaderLocation: 1, offset: 8, format: 'float32x3' },
                { shaderLocation: 2, offset: 20, format: 'float32x2' },
                { shaderLocation: 3, offset: 28, format: 'float32' },
              ],
            },
          ],
        },
        fragment: {
          module,
          entryPoint: 'fs',
          targets: [{ format }],
        },
        primitive: { topology: 'triangle-list' },
      });
      const vertexBuffer = device.createBuffer({
        size: 14000 * FLOATS * 4,
        usage: usage.VERTEX | usage.COPY_DST,
      });
      const webgpuContext = context.getContext('webgpu');
      if (!webgpuContext) return false;
      webgpuContext.configure({ device, format, alphaMode: 'opaque' });
      drawFrame = (spin: number) => {
        const geometry = buildGeometry(spin);
        device.queue.writeBuffer(vertexBuffer, 0, geometry);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginRenderPass({
          colorAttachments: [
            {
              view: webgpuContext.getCurrentTexture().createView(),
              clearValue: { r: 0.035, g: 0.045, b: 0.065, a: 1 },
              loadOp: 'clear',
              storeOp: 'store',
            },
          ],
        });
        pass.setPipeline(pipeline);
        pass.setVertexBuffer(0, vertexBuffer);
        pass.draw(geometry.length / FLOATS);
        pass.end();
        device.queue.submit([encoder.finish()]);
      };
      return true;
    } catch {
      return false;
    }
  }

  function initWebGl2(context: any): boolean {
    try {
      const gl = context.getContext('webgl2', { antialias: true, alpha: false });
      if (!gl) return false;
      const vertexSource = `#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in vec2 aLocal;
layout(location = 3) in float aAtom;
out vec3 vColor;
out vec2 vLocal;
out float vAtom;
void main() {
  gl_Position = vec4(aPos.x / 320.0 * 2.0 - 1.0, 1.0 - aPos.y / 220.0 * 2.0, 0.0, 1.0);
  vColor = aColor;
  vLocal = aLocal;
  vAtom = aAtom;
}`;
      const fragmentSource = `#version 300 es
precision highp float;
in vec3 vColor;
in vec2 vLocal;
in float vAtom;
out vec4 outColor;
void main() {
  if (vAtom > 0.5) {
    if (dot(vLocal, vLocal) > 1.0) discard;
    float shade = 0.72 + 0.28 * (1.0 - vLocal.y * 0.5);
    outColor = vec4(vColor * shade, 1.0);
  } else {
    outColor = vec4(vColor, 1.0);
  }
}`;
      const compile = (type: number, source: string) => {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
          throw new Error(gl.getShaderInfoLog(shader) ?? 'shader compile failed');
        }
        return shader;
      };
      const program = gl.createProgram();
      gl.attachShader(program, compile(gl.VERTEX_SHADER, vertexSource));
      gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragmentSource));
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        throw new Error(gl.getProgramInfoLog(program) ?? 'program link failed');
      }
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, 14000 * FLOATS * 4, gl.DYNAMIC_DRAW);
      const stride = FLOATS * 4;
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 8);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 2, gl.FLOAT, false, stride, 20);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 1, gl.FLOAT, false, stride, 28);
      gl.viewport(0, 0, WIDTH * 2, HEIGHT * 2);
      gl.clearColor(0.035, 0.045, 0.065, 1);
      drawFrame = (spin: number) => {
        const geometry = buildGeometry(spin);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.useProgram(program);
        gl.bindVertexArray(vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, geometry);
        gl.drawArrays(gl.TRIANGLES, 0, geometry.length / FLOATS);
      };
      return true;
    } catch {
      return false;
    }
  }

  onMount(() => {
    const media =
      typeof window.matchMedia === 'function'
        ? window.matchMedia('(prefers-reduced-motion: reduce)')
        : null;
    let reduced = media?.matches ?? false;
    angle = reduced ? 0.65 : 0;
    let spin = angle;

    const startLoop = () => {
      if (!reduced && !raf) {
        const tick = () => {
          if (disposed) return;
          spin += 0.008;
          angle = spin;
          drawFrame?.(spin);
          raf = requestAnimationFrame(tick);
        };
        raf = requestAnimationFrame(tick);
      }
    };
    const stopLoop = () => {
      if (raf) {
        cancelAnimationFrame(raf);
        raf = 0;
      }
    };

    const setup = async () => {
      const element = canvas;
      if (!element) {
        renderer = 'svg';
        svgVisible = true;
        return;
      }
      element.width = WIDTH * 2;
      element.height = HEIGHT * 2;
      const hasGpu = Boolean((navigator as any).gpu);
      if (hasGpu && (await initWebGpu(element))) {
        if (disposed) return;
        renderer = 'webgpu';
        svgVisible = false;
        drawFrame?.(reduced ? 0.65 : spin);
        startLoop();
        return;
      }
      // Reset any partially acquired context before trying WebGL2.
      if (initWebGl2(element)) {
        if (disposed) return;
        renderer = 'webgl2';
        svgVisible = false;
        drawFrame?.(reduced ? 0.97 : spin);
        startLoop();
        return;
      }
      renderer = 'svg';
      svgVisible = true;
    };
    void setup();

    const onChange = () => {
      reduced = media?.matches ?? false;
      if (reduced) {
        stopLoop();
        spin = 0.65;
        angle = spin;
        drawFrame?.(spin);
      } else {
        startLoop();
      }
    };
    media?.addEventListener?.('change', onChange);
    return () => {
      disposed = true;
      stopLoop();
      media?.removeEventListener?.('change', onChange);
    };
  });
</script>

<div class="lattice" data-testid="lattice" data-renderer={renderer} data-material={material}>
  <canvas
    bind:this={canvas}
    class="canvas"
    style:display={svgVisible ? 'none' : 'block'}
    aria-hidden="true"
  ></canvas>
  {#if svgVisible}
    <svg
      viewBox="0 0 {WIDTH} {HEIGHT}"
      role="img"
      aria-label="Diamond crystal lattice of {material}"
    >
      {#each svgBonds as bond}
        <line x1={bond.x1} y1={bond.y1} x2={bond.x2} y2={bond.y2} class="bond" />
      {/each}
      {#each svgAtoms as atom}
        <circle
          cx={atom.x}
          cy={atom.y}
          r={atom.r}
          class:accent={atom.sublattice === 1}
          class:host={atom.sublattice === 0}
        />
      {/each}
    </svg>
  {:else}
    <span class="sr-only">Diamond crystal lattice of {material}, rendered on canvas.</span>
  {/if}
</div>

<style>
  .lattice {
    position: relative;
    width: 100%;
    max-width: 360px;
    aspect-ratio: 320 / 220;
    border: var(--hairline);
    border-radius: 12px;
    overflow: hidden;
    background: var(--bg);
  }
  .canvas {
    width: 100%;
    height: 100%;
  }
  svg {
    width: 100%;
    height: 100%;
    display: block;
  }
  .bond {
    stroke: var(--ink-dim);
    stroke-width: 2;
    stroke-linecap: round;
  }
  circle {
    stroke: var(--bg);
    stroke-width: 1;
  }
  circle.accent {
    fill: var(--accent);
  }
  circle.host {
    fill: var(--ink-dim);
  }
  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
  }
</style>
