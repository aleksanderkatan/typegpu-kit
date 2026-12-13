import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import { mat4 } from 'wgpu-matrix';
import { cameras } from '../src/index.ts';

it('casts the rays of the CPU on the GPU, off axis and sheared, and looks back along them', async () => {
  const root = await gpuRoot();
  const out = root.createMutable(d.arrayOf(d.vec3f, 3));
  const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const view = cameras.current.$;
    const ray = cameras.rayOf(view, d.vec2f(0.3, -0.6));
    out.$[0] = d.vec3f(ray.origin);
    out.$[1] = d.vec3f(ray.direction);
    out.$[2] = cameras.towards(view, ray.origin + ray.direction);
  });

  const sheared = mat4.ortho(-7, 13, -6, 4, 0.1, 100);
  sheared.set([0.02, -0.05], 8);
  for (const projection of [mat4.frustum(-0.15, 0.25, -0.1, 0.2, 0.1, 100), sheared]) {
    const camera = cameras.custom(root);
    camera.write(mat4.lookAt([3, 4, 5], [0, 0, 0], [0, 1, 0]), projection);
    root.pipe(camera.inject()).createComputePipeline({ compute }).dispatchWorkgroups(1);

    const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
    camera.ray(0.3, -0.6, ray);
    const expected = [...ray.origin, ...ray.direction, ...ray.direction.map((each) => -each)];
    const seen = (await out.read()).flatMap((each) => [...each]);
    seen.forEach((each, i) => expect(each).toBeCloseTo(expected[i], 4));
  }
  root.destroy();
});
