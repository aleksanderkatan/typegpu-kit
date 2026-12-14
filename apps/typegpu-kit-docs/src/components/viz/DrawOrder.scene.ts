import {
  cameras,
  instances,
  lighting,
  materials,
  meshPool,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { linear, litStage } from './stage.ts';
import type { ExampleScene } from 'typegpu-kit-examples/contract';
import { hexToRgb } from '@typegpu/color';

const paneColors = [
  hexToRgb('#3869E5'),
  hexToRgb('#ED627E'),
  hexToRgb('#734124'),
  hexToRgb('#FFF774'),
  hexToRgb('#355069'),
  hexToRgb('#58F1FA'),
  hexToRgb('#6E4A81'),
] as const;

const farFirst = tgpu.fn(
  [d.u32],
  d.f32,
)((row) => {
  'use gpu';
  return -std.distance(cameras.current.$.position, instances.Instance.position(row));
});

export type Order = 'unsorted' | 'sorted';
export interface DrawOrderScene extends ExampleScene {
  order(newOrder: Order): void;
}
export async function createScene(root: TgpuRoot, surface: Surface): Promise<DrawOrderScene> {
  // meshes
  const pool = meshPool.create(root, { vertices: 256, indices: 512, capacity: 2 });
  const ground = pool.add(meshes.plane({ width: 8, depth: 8 }));
  const glassPane = pool.add(meshes.box({ width: 1, height: 1, depth: 0.05 }));

  // instances
  const groundInstances = instances.create(root, pool, { capacity: 1 });
  groundInstances.add(ground, { position: [0, 0, 0], ...materials.matte(linear(0.1, 0.1, 0.1)) });

  const glassPaneInstances = instances.create(root, pool, { capacity: 7 });
  paneColors.forEach((color, i) => {
    const [width, height] = i % 2 === 0 ? [1, 2] : [2, 1];
    const z = (i - 3) * 0.5;
    const values = {
      position: [0, height / 2, z],
      scale: [width, height, 1],
      ...materials.glossy(color, 0.3),
      opacity: 0.7,
    } as const;
    glassPaneInstances.add(glassPane, values);
  });

  // scene
  const groundRenderer = groundInstances.renderer();
  const unsortedRenderer = glassPaneInstances.renderer({ blend: 'translucent' });
  const sortedRenderer = glassPaneInstances.renderer({
    blend: 'translucent',
    cull: true,
    order: farFirst,
  });

  const light = lighting.create(root, { settings: { sunDirection: [0.4, 1, 0.3] } });
  const stage = litStage(root, surface, {
    camera: { target: [0, 0, 0], distance: 6.7, pitch: 0.4, yaw: 0 },
  });
  const scene = stage.lit(light);
  const groundDrawing = scene.add(groundRenderer);
  const unsortedDrawing = scene.add(unsortedRenderer);
  const sortedDrawing = scene.add(sortedRenderer);

  // frame
  let order: Order = 'sorted';
  return {
    order(newOrder: Order) {
      order = newOrder;
    },

    frame(frame: Frame) {
      stage.view.goal.yaw += (frame.dt * Math.PI) / 8;
      stage.view.update(frame.dt);

      stage.screen.fit();
      groundInstances.flush();
      glassPaneInstances.flush();

      if (order === 'sorted') {
        const cullingPass = frame.encoder.beginComputePass();
        sortedRenderer.cull(cullingPass);
        cullingPass.end();
      }

      const pass = scene.begin(frame);
      groundDrawing.draw(pass);
      (order === 'sorted' ? sortedDrawing : unsortedDrawing).draw(pass);
      pass.end();

      stage.present(frame);
    },

    destroy() {
      scene.destroy();
      stage.destroy();
      light.destroy();
      glassPaneInstances.destroy();
      groundInstances.destroy();
      pool.destroy();
    },
  };
}
