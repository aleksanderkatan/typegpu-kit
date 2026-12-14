import {
  d,
  std,
  tgpu,
  type IndirectFlag,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuMutable,
  type TgpuReadonly,
  type TgpuRoot,
  type TgpuUniform,
  type TgpuVar,
  type WithBinding,
} from 'typegpu';
import { layer } from '../passes.ts';
import * as pipelines from '../pipelines.ts';
import * as sorter from '../sorter.ts';
import * as workgroup from '../workgroup.ts';

const WORKGROUP = 256;
/** Words in a `drawIndexedIndirect` record. */
export const RECORD = 5;

// TODO: use @typegpu/algo function once the package is published and this is exported
function sortableF32(v: number): number {
  'use gpu';
  const bits = std.select(std.bitcast(d.f32, d.u32)(v), 0, v === 0);
  return bits ^ std.select(d.u32(0x80000000), 0xffffffff, bits >= 0x80000000);
}

export interface CullingOptions {
  /**
   * Gives the mesh count for the listing header and draw records. It must fit in one workgroup.
   */
  readonly meshes: number;
  /** Sets the maximum number of rows. */
  readonly capacity: number;
  /** Gives the number of layers, a visible list and draws for each. */
  readonly layers: number;
  /** Controls whether each draw uses `firstInstance` to start at its mesh rows. */
  readonly firstInstance: boolean;
  /** Lists mesh start offsets followed by the live rows for each mesh, as written by `flush`. */
  readonly listed: TgpuReadonly<d.WgslArray<d.U32>>;
  /** Holds the number of rows in the listing. */
  readonly entries: TgpuUniform<d.U32>;
  /** Returns the mesh index for a row. */
  readonly meshOf: (row: number) => number;
  /** Returns whether the camera injected into the configuration can see a row. */
  readonly seen: (row: number) => boolean;
  /** Reports whether a layer draws this frame, so `record` culls only those. */
  readonly active: (layer: number) => boolean;
  /**
   * Returns the number a seen row sorts by within its mesh's list, ascending. It runs for every
   * slot, so it also reads culled rows and stale rows past the listing, whose numbers go unused.
   */
  readonly order?: ((row: number) => number) | undefined; // TODO: consider strong typing
}

/** This culling result lists visible rows and provides one draw per mesh, for each layer. */
export interface Culling {
  /** Reports the number of layers. */
  readonly layers: number;
  /**
   * Holds, for each layer, mesh start offsets followed by visible rows for each mesh. Layer `k`
   * starts at `k * (meshes + capacity)`, and its start offsets index the whole buffer.
   */
  readonly culled: TgpuBuffer<d.WgslArray<d.U32>> & StorageFlag;
  /**
   * Holds one `drawIndexedIndirect` record per mesh for each layer, layer by layer. Culling writes
   * the instance count and start.
   */
  readonly draws: TgpuBuffer<d.WgslArray<d.U32>> & IndirectFlag & StorageFlag;
  /** Records culling of every active layer for the first `rows` entries in the listing. */
  record(pass: TgpuComputePass, rows: number): void;
  initAsync(): Promise<void>;
  destroy(): void;
}

/**
 * Creates two kernels that cull rows against the camera in `cfg`. They preserve listing order to
 * keep draw order stable across frames. The first marks visible rows and counts them by block
 * and mesh. The second uses a block scan to place each visible row after the visible rows that
 * precede it. With `order`, a kernel between them keys each slot and a sort orders the keys, and
 * the second places rows in key order instead. All dispatch over every active layer at once, y
 * indexing the active layers' list, and the kernels read the layer through `passes.layer`.
 */
export function createCulling(root: TgpuRoot, cfg: WithBinding, options: CullingOptions): Culling {
  const { meshes, capacity, layers, firstInstance, listed, entries, meshOf, seen, active } =
    options;
  const blocks = Math.ceil(capacity / WORKGROUP);
  const span = meshes + capacity;

  // Share one binding to leave storage slots for kind callbacks
  const scratchBuffer = root
    .createBuffer(createScratch(capacity, blocks, meshes, layers))
    .$usage('storage');
  const culledBuffer = root.createBuffer(d.arrayOf(d.u32, span * layers)).$usage('storage');
  const drawBuffer = root
    .createBuffer(d.arrayOf(d.u32, meshes * RECORD * layers))
    .$usage('storage', 'indirect');

  const scratch = scratchBuffer.as('mutable');
  const layerOrderAt = d.memoryLayoutOf(scratchBuffer.dataType, (each) => each.layerOrder).offset;
  const layerOrder = new Uint32Array(layers);
  // No layer index, so the first `record` writes the layer order
  const written = new Uint32Array(layers).fill(0xffffffff);
  const layerAt = (y: number) => {
    'use gpu';
    return layers > 1 ? scratch.$.layerOrder[y] : y;
  };
  const culled = culledBuffer.as('mutable');
  const draws = drawBuffer.as('mutable');

  const seenInBlock = tgpu.workgroupVar(d.atomic(d.u32));
  const seenOfMesh = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), meshes));
  const before = tgpu.workgroupVar(d.atomic(d.u32));
  const prefix = workgroup.scan(workgroup.sum(d.u32), WORKGROUP);
  const culledLayer = tgpu.privateVar(d.u32);
  const layerOf = tgpu
    .fn(
      [],
      d.u32,
    )(() => culledLayer.$)
    .$name('culled layer');

  const builtins = {
    gid: d.builtin.globalInvocationId,
    lid: d.builtin.localInvocationIndex,
    wid: d.builtin.workgroupId,
  };

  // Store the mesh index above bit 0, which marks visibility
  const mark = tgpu.computeFn({ workgroupSize: [WORKGROUP], in: builtins })(({ gid, lid, wid }) => {
    'use gpu';
    if (lid === 0) std.atomicStore(seenInBlock.$, 0);
    if (lid < meshes) std.atomicStore(seenOfMesh.$[lid], 0);
    std.workgroupBarrier();

    const k = layerAt(gid.y);
    culledLayer.$ = k;
    const t = gid.x;
    if (t < entries.$) {
      const row = listed.$[meshes + t];
      const mesh = d.u32(meshOf(row));
      let visible = d.u32(0);
      if (seen(row)) {
        visible = 1;
        std.atomicAdd(seenInBlock.$, 1);
        std.atomicAdd(seenOfMesh.$[mesh], 1);
      }
      scratch.$.marks[k * capacity + t] = (mesh << 1) | visible;
    }
    std.workgroupBarrier();

    if (lid === 0) scratch.$.sums[k * blocks + wid.x] = std.atomicLoad(seenInBlock.$);
    if (lid < meshes) {
      const here = std.atomicLoad(seenOfMesh.$[lid]);
      if (here > 0) std.atomicAdd(scratch.$.counts[k * meshes + lid], here);
    }
  });

  const place = tgpu.computeFn({ workgroupSize: [WORKGROUP], in: builtins })(({
    gid,
    lid,
    wid,
  }) => {
    'use gpu';
    if (lid === 0) std.atomicStore(before.$, 0);
    std.workgroupBarrier();

    const k = layerAt(gid.y);
    let earlier = d.u32(0);
    for (let block = lid; block < wid.x; block += WORKGROUP) {
      earlier += scratch.$.sums[k * blocks + block];
    }
    std.atomicAdd(before.$, earlier);

    const t = gid.x;
    const listedHere = t < entries.$;
    let marked = d.u32(0);
    if (listedHere) marked = scratch.$.marks[k * capacity + t];
    const visible = marked & 1;

    const ahead = prefix(visible, lid);
    if (!listedHere) return;

    const base = k * span;
    const at = base + meshes + std.atomicLoad(before.$) + ahead;
    if (visible === 1) culled.$[at] = listed.$[meshes + t];

    // Only the first row of each mesh writes and resets its draw count
    const mesh = marked >>> 1;
    if (listed.$[mesh] === meshes + t) {
      const record = (k * meshes + mesh) * RECORD;
      culled.$[base + mesh] = at;
      draws.$[record + 1] = std.atomicExchange(scratch.$.counts[k * meshes + mesh], 0);
      if (firstInstance) draws.$[record + 4] = at;
    }
  });

  // Each invocation reads the layer it culls for, not the layer of a pass
  const culling = cfg.with(layer, layerOf);
  const marking = culling.createComputePipeline({ compute: mark });
  const { order } = options;
  const sorting =
    order &&
    createSorting(root, culling, {
      ...options,
      order,
      blocks,
      span,
      layerAt,
      culledLayer,
      scratch,
      culled,
      draws,
    });
  const placing = sorting?.placing ?? culling.createComputePipeline({ compute: place });

  return {
    layers,
    culled: culledBuffer,
    draws: drawBuffer,

    record(pass, rows) {
      if (rows === 0) return;
      let count = 0;
      for (let k = 0; k < layers; k++) if (active(k)) layerOrder[count++] = k;
      if (count === 0) return;
      let same = true;
      for (let i = 0; i < count; i++) same &&= layerOrder[i] === written[i];
      if (!same && layers > 1) {
        for (let i = 0; i < count; i++) written[i] = layerOrder[i];
        root.device.queue.writeBuffer(
          root.unwrap(scratchBuffer),
          layerOrderAt,
          layerOrder,
          0,
          count,
        );
      }
      const groups = Math.ceil(rows / WORKGROUP);
      pass.setPipeline(marking);
      pass.dispatchWorkgroups(groups, count);
      sorting?.record(pass, count);
      pass.setPipeline(placing);
      pass.dispatchWorkgroups(groups, count);
    },

    async initAsync() {
      await pipelines.compile([marking, placing, ...(sorting?.compiled ?? [])]);
    },

    destroy() {
      scratchBuffer.destroy();
      culledBuffer.destroy();
      drawBuffer.destroy();
      sorting?.destroy();
    },
  };
}

// This function exists solely so that it is easier to type Scratch.
function createScratch(capacity: number, blocks: number, meshes: number, layers: number) {
  return d
    .struct({
      marks: d.arrayOf(d.u32, capacity * layers),
      sums: d.arrayOf(d.u32, blocks * layers),
      counts: d.arrayOf(d.atomic(d.u32), meshes * layers),
      /** The active layers, in order, that each row of workgroups culls. */
      layerOrder: d.arrayOf(d.u32, layers),
    })
    .$name('Scratch');
}
type Scratch = ReturnType<typeof createScratch>;

interface SortingContext extends CullingOptions {
  readonly order: (row: number) => number;
  readonly blocks: number;
  readonly span: number;
  readonly layerAt: (y: number) => number;
  readonly culledLayer: TgpuVar<'private', d.U32>;
  readonly scratch: TgpuMutable<Scratch>;
  readonly culled: TgpuMutable<d.WgslArray<d.U32>>;
  readonly draws: TgpuMutable<d.WgslArray<d.U32>>;
}

/**
 * Keys every slot by layer, visibility, mesh and `order`, sorts the keys, and returns a placing
 * pipeline that lists seen rows in key order, mesh by mesh, and writes each mesh's draw.
 */
function createSorting(root: TgpuRoot, culling: WithBinding, ctx: SortingContext) {
  // key = [layerBits][unseenBit][meshBits][orderBits]
  const layerBits = ctx.layers > 1 ? bitLength(ctx.layers - 1) : 0;
  const unseenBit = 1;
  const meshBits = bitLength(ctx.meshes - 1);
  const orderBits = 32 - layerBits - unseenBit - meshBits;

  const layerShift = 32 - layerBits;
  const unseenMask = tgpu.const(d.u32, 2 ** (layerShift - 1));
  const meshMask = tgpu.const(d.u32, 2 ** meshBits - 1);

  const keyOf = tgpu.fn(
    [d.u32, d.bool, d.u32, d.f32],
    d.u32,
  )((k, unseen, mesh, value) => {
    'use gpu';
    let key = d.u32(0);
    if (layerBits !== 0) {
      key |= k << layerShift;
    }
    if (unseen) {
      key |= unseenMask.$;
    }
    key |= mesh << orderBits;
    key |= sortableF32(value) >>> (32 - orderBits);
    return key;
  });
  const unseenOfKey = tgpu.fn(
    [d.u32],
    d.bool,
  )((key) => {
    'use gpu';
    return (key & unseenMask.$) !== 0;
  });
  const meshOfKey = tgpu.fn(
    [d.u32],
    d.u32,
  )((key) => {
    'use gpu';
    return (key >>> orderBits) & meshMask.$;
  });

  const Schema = d.arrayOf(d.u32, ctx.capacity * ctx.layers);
  const keys = root.createMutable(Schema, (buffer) => {
    const words = new Uint32Array(buffer.arrayBuffer);
    for (let k = 0; k < ctx.layers; k++) {
      words.fill(k << layerShift, k * ctx.capacity, (k + 1) * ctx.capacity);
    }
  });
  const slots = root.createMutable(Schema);
  const byKey = sorter.create(root, keys.buffer, { values: slots.buffer });

  const computeKeysOfSlots = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const k = ctx.layerAt(gid.y);
    ctx.culledLayer.$ = k;
    const t = gid.x;
    if (t >= ctx.capacity) {
      return;
    }

    const at = k * ctx.capacity + t;
    const marked = ctx.scratch.$.marks[at];
    const visible = t < ctx.entries.$ && (marked & 1) === 1;

    const value = d.f32(ctx.order(ctx.listed.$[ctx.meshes + t]));

    keys.$[at] = keyOf(k, !visible, marked >>> 1, value);
    slots.$[at] = t;
  });

  /** Places each layer's seen rows in key order, mesh by mesh, and writes each mesh's draw. */
  const arrange = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const k = ctx.layerAt(gid.y);
    const t = gid.x;
    if (t >= ctx.entries.$) return;
    const at = k * ctx.capacity + t;

    // Only the first listed row of each mesh writes and resets its draw count
    const listedMesh = ctx.scratch.$.marks[at] >>> 1;
    if (ctx.listed.$[listedMesh] === ctx.meshes + t) {
      const record = (k * ctx.meshes + listedMesh) * RECORD;
      ctx.draws.$[record + 1] = std.atomicExchange(
        ctx.scratch.$.counts[k * ctx.meshes + listedMesh],
        0,
      );
    }

    const key = keys.$[at];
    if (unseenOfKey(key)) return;
    const mesh = meshOfKey(key);
    const base = k * ctx.span;
    const where = base + ctx.meshes + t;
    ctx.culled.$[where] = ctx.listed.$[ctx.meshes + slots.$[at]];
    let starts = t === 0;
    if (t > 0) starts = meshOfKey(keys.$[at - 1]) !== mesh;
    if (starts) {
      ctx.culled.$[base + mesh] = where;
      if (ctx.firstInstance) ctx.draws.$[(k * ctx.meshes + mesh) * RECORD + 4] = where;
    }
  });

  const keying = culling.createComputePipeline({ compute: computeKeysOfSlots });
  const placing = culling.createComputePipeline({ compute: arrange });

  return {
    placing,
    compiled: [keying, byKey],
    /** Keys and sorts the slots of `count` active layers, between marking and placing. */
    record(pass: TgpuComputePass, count: number) {
      pass.setPipeline(keying);
      pass.dispatchWorkgroups(ctx.blocks, count);
      byKey.sort(pass);
    },
    destroy() {
      byKey.destroy();
      keys.buffer.destroy();
      slots.buffer.destroy();
    },
  };
}

function bitLength(n: number): number {
  return n === 0 ? 1 : 32 - Math.clz32(n);
}
