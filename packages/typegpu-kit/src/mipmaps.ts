/**
 * Fills a texture's mip levels in your encoder, each texel combining a 2×2 block of the level
 * above with a `'use gpu'` function: a mean for sampling, the farthest depth for occlusion.
 *
 * @module
 */

import {
  d,
  std,
  tgpu,
  type SampledFlag,
  type TgpuCommandEncoder,
  type TgpuComputePass,
  type TgpuRoot,
  type TgpuTexture,
} from 'typegpu';
import { fill, floatLayers, one } from './fill.ts';

/** This type combines four texels, left to right and then top to bottom, into one. */
export type Combine = (a: d.v4f, b: d.v4f, c: d.v4f, e: d.v4f) => d.v4f;

/** Averages the four texels, a box filter for textures you sample. */
export const mean: Combine = (a, b, c, e) => {
  'use gpu';
  return (a + b + c + e) * 0.25;
};

/** Keeps the largest of the four per channel, such as the farthest depth over a block. */
export const largest: Combine = (a, b, c, e) => {
  'use gpu';
  return std.max(std.max(a, b), std.max(c, e));
};

/** Keeps the smallest of the four per channel, such as the nearest depth over a block. */
export const smallest: Combine = (a, b, c, e) => {
  'use gpu';
  return std.min(std.min(a, b), std.min(c, e));
};

export interface Options {
  /** Combines a 2×2 block of the level above into one texel. @gpu */
  combine: Combine;
  /**
   * `'conservative'` also combines the last row and column of an odd side. `combine` must give
   * the same result in any order or grouping and with repeats, as `smallest` and `largest` do, so
   * `mean` throws. Default 2×2 blocks, which leave them out.
   */
  coverage?: 'conservative';
  /**
   * Fills level 0 from this texture's 2×2 blocks too, such as the depth a pyramid of farthest
   * depths starts from. It has as many array layers, and blocks past its edge repeat its last
   * texels. Default leaving level 0 to you.
   */
  source?: TgpuTexture & SampledFlag;
}

/** This type fills a texture's mip levels each time it records. */
export interface Mipmaps {
  /**
   * Records the levels in order. A texture with `storage` usage fills in a compute pass, the
   * pass given or one of its own on the encoder. Another fills in render passes on the encoder.
   */
  record(target: TgpuCommandEncoder | TgpuComputePass): void;
  /** Compiles the pipeline. Calling it is optional. */
  initAsync(): Promise<void>;
  /**
   * Returns mipmaps of another texture of this one's format and usage, filled through the same
   * pipeline from its own `source` or level 0, with their bind groups made now: the other texture
   * of a pair, or the one a resize puts in this one's place.
   */
  of(texture: TgpuTexture & SampledFlag, source?: TgpuTexture & SampledFlag): Mipmaps;
}

/** Throws unless the levels can read `from`, which `what` names in the message. */
function sampled(from: TgpuTexture, what: string) {
  if (!from.usableAsSampled) throw new Error(`${what} requires 'sampled' usage.`);
}

/**
 * Creates what fills a texture's mip levels, every array layer of each, from the level above. A
 * level of odd size leaves the last texels of the one above out, unless `coverage` is set.
 *
 * @owns a pipeline, a bind group per level: the kernel or the draw that fills a level, and the
 * views each level reads and writes
 * @records `record` after whatever writes level 0 or `source`, before what reads the levels
 * @param texture a 2D float colour texture with `storage` or `render` usage, and `sampled` usage
 * @returns mipmaps that record into the texture
 */
export function create(
  root: TgpuRoot,
  texture: TgpuTexture & SampledFlag,
  options: Options,
): Mipmaps {
  const { combine, source } = options;
  const conservative = options.coverage === 'conservative';
  if (conservative && combine === mean) {
    throw new Error(
      'Conservative coverage repeats texels, which `mipmaps.mean` would weigh twice. Combine with `mipmaps.smallest`, `mipmaps.largest` or the like.',
    );
  }
  const read = tgpu.bindGroupLayout({
    above: { texture: d.texture2dArray(d.f32), sampleType: 'unfilterable-float' },
  });
  const above = (from: TgpuTexture & SampledFlag, view = {}) =>
    root.createBindGroup(read, {
      above: from.createView(d.texture2dArray(d.f32), {
        ...view,
        sampleType: 'unfilterable-float',
        // A depth-stencil format binds its depth alone, in the format of that aspect
        ...(from.props.format.includes('stencil') && {
          aspect: 'depth-only' as const,
          format: from.props.format === 'depth24plus-stencil8' ? 'depth24plus' : 'depth32float',
        }),
      }),
    });
  const at = (x: number, y: number, layer: number) => {
    'use gpu';
    const last = d.vec2i(std.textureDimensions(read.$.above)) - 1;
    return std.textureLoad(read.$.above, std.min(d.vec2i(x, y), last), layer, 0);
  };
  const block = (texel: d.v2u, layer: number) => {
    'use gpu';
    const x = d.i32(texel.x) * 2;
    const y = d.i32(texel.y) * 2;
    let kept = combine(
      at(x, y, layer),
      at(x + 1, y, layer),
      at(x, y + 1, layer),
      at(x + 1, y + 1, layer),
    );
    if (conservative) {
      // Over an odd side a texel covers three, so add the third column, row and corner
      const odd = std.textureDimensions(read.$.above) % 2;
      if (odd.x === 1) kept = combine(kept, at(x + 2, y, layer), at(x + 2, y + 1, layer), kept);
      if (odd.y === 1) kept = combine(kept, at(x, y + 2, layer), at(x + 1, y + 2, layer), kept);
      if (odd.x + odd.y === 2) kept = combine(kept, at(x + 2, y + 2, layer), kept, kept);
    }
    return kept;
  };
  const filling = fill(root, texture, block);
  // Level k reads level k - 1, and level 0 reads `source`
  const of = (target: TgpuTexture & SampledFlag, from?: TgpuTexture & SampledFlag): Mipmaps => {
    const filled = filling(target, (layers) => {
      sampled(target, 'A texture whose mip levels fill');
      const steps = [];
      if (from) {
        const count = floatLayers(from, 'A mipmaps source');
        sampled(from, 'A mipmaps source');
        if (count !== layers) {
          throw new Error(
            `The mipmaps source has ${count} array layers. It must match the destination texture, which has ${layers}.`,
          );
        }
        const sides = [0, 1].map((i) => Math.max(1, (from.props.size[i] ?? 1) >> 1));
        if (conservative && sides.some((side, i) => (target.props.size[i] ?? 1) < side)) {
          throw new Error(`Conservative coverage needs a level 0 of at least ${sides.join('×')}.`);
        }
        steps.push({ level: 0, group: above(from) });
      }
      const levels = target.props.mipLevelCount ?? 1;
      for (let level = 1; level < levels; level++) {
        steps.push({ level, group: above(target, one(level - 1)) });
      }
      return steps;
    });
    return { ...filled, of };
  };
  return of(texture, source);
}
