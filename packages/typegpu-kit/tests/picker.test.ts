import { d, tgpu } from 'typegpu';
import { describe, expect, it } from 'vitest';
import { cameras, frames, picker } from '../src/index.ts';
import { recordingRoot } from '../src/testing.ts';
import { recorded } from './recorded.ts';

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

const position = () => {
  'use gpu';
  return d.vec3f();
};

function setup(options: Partial<picker.Options> = {}) {
  const recording = recordingRoot();
  const { root } = recording;
  const size = { width: 200, height: 100 };
  const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
  const places = root.createReadonly(d.arrayOf(d.vec3f, 100));
  const hits = picker.create(root, view, {
    capacity: 100,
    size,
    position: (i) => {
      'use gpu';
      return d.vec3f(places.$[i]);
    },
    ...options,
  });

  return { recording, root, view, hits, size };
}

describe('picker', () => {
  it('picks in one dispatch a pass, at the second point, the latest size and the first span', () => {
    let spans = 0;
    const { recording, root, hits, size } = setup({ span: () => 70 + spans++ });
    Object.assign(size, { width: 400, height: 200, pixelRatio: 2 });
    const writes = recording.log.writes.length;

    const encoder = root.createCommandEncoder();
    const pass = encoder.beginComputePass();
    hits.pick(pass, 0.25, 0.25);
    hits.pick(pass, 0.75, 0.5);
    pass.end();
    encoder.submit();

    expect(recording.log.pipelines).toBe(1);
    expect(recording.log.events.filter((event) => event === 'dispatch')).toHaveLength(1);
    expect(recording.log.writes.slice(writes).map((write) => write.size)).toEqual([24, 4, 24, 4]);
    const pointer = recording.bytes(recording.log.writes.at(-2)!.buffer).slice().buffer;
    expect([...new Float32Array(pointer, 0, 5)]).toEqual([0.75, 0.5, 400, 200, 2]);
    expect(new Uint32Array(pointer)[5]).toBe(70);

    const kernel = recording.log.shaders.at(-1)!;
    expect(kernel).toMatch(/let at = \(\w+\.at \* \(\*pixels\)\);/);
    expect(kernel).toMatch(/if \(\(gap > \(\(\w+\.reach \* ratio\) \+ across\)\)\)/);
  });

  it('clears the key without a dispatch for an empty span, and keeps another within its slots', () => {
    let span = 0;
    const { recording, root, hits } = setup({ span: () => span });
    const pass = root.createCommandEncoder().beginComputePass();
    hits.pick(pass, 0, 0);
    expect(recording.log.writes.at(-1)!.size).toBe(4);
    expect(recording.log.events).not.toContain('dispatch');

    const kept = [-1, 70.5, 101, NaN].map((given) => {
      span = given;
      hits.pick(root.createCommandEncoder().beginComputePass(), 0, 0);
      const pointer = recording.bytes(recording.log.writes.at(-2)!.buffer).slice().buffer;
      return new Uint32Array(pointer)[5];
    });
    expect(kept).toEqual([0, 70, 100, 0]);
  });

  it('creates nothing in a steady frame that picks and reads', () => {
    const { recording, hits } = setup({ hz: 30 });
    const loop = frames.create(recording.root, (frame) => {
      const pass = frame.encoder.beginComputePass();
      hits.pick(pass, 0.05, 0.1);
      pass.end();
      hits.result.capture(frame);
    });

    loop.run(0);
    loop.run(0.1);
    const before = recording.log.counts();

    loop.run(0.2);
    loop.run(0.3);
    expect(recording.log.counts()).toEqual(before);
  });

  it('copies a tap without hz in the frame that picked, and in no other', async () => {
    const { recording, hits } = setup();
    let tap: [number, number] | undefined;
    const loop = frames.create(recording.root, (frame) => {
      const pass = frame.encoder.beginComputePass();
      if (tap) hits.pick(pass, ...tap);
      pass.end();
      hits.result.capture(frame);
      tap = undefined;
    });
    const copies = () => recording.log.events.filter((event) => event === 'copy-buffer').length;

    loop.run(0);
    tap = [0.5, 0.5];
    loop.run(0.1);
    expect(copies()).toBe(1);

    await settle();
    loop.run(0.2);
    loop.run(0.3);
    expect(copies()).toBe(1);
    expect(hits.result.take()).toBeNull(); // the recording root's key reads back as none
    expect(hits.result.latestFrame).toBe(1);
  });

  it('copies at the rate with hz, though it picks every frame', () => {
    const { recording, hits } = setup({ hz: 5 });
    const loop = frames.create(recording.root, (frame) => {
      const pass = frame.encoder.beginComputePass();
      hits.pick(pass, 0.05, 0.1);
      pass.end();
      hits.result.capture(frame);
    });

    for (let i = 0; i < 6; i++) loop.run(i / 30);
    expect(recording.log.events.filter((event) => event === 'copy-buffer')).toHaveLength(1);
  });

  it('clears the key without a dispatch, and settles the readback to null', async () => {
    const { recording, root, hits } = setup({ hz: 1 });
    const loop = frames.create(root, (frame) => hits.result.capture(frame));
    loop.run(0);
    await settle();
    const events = await recorded(recording.log, async () => {
      hits.clear();
      loop.run(0.1);
      await settle();
    });

    const cleared = recording.log.writes.at(-1)!;
    expect([...new Uint32Array(recording.bytes(cleared.buffer).slice().buffer)]).toEqual([
      picker.none,
    ]);
    expect(events).not.toContain('dispatch');
    expect(events).toContain('copy-buffer');
    expect(hits.result.latestFrame).toBe(1);
    expect(hits.result.latest).toBeNull();
  });

  it('lets another kernel act on the pick through its inject', async () => {
    const { recording, root, hits } = setup();
    const marked = root.createMutable(d.u32);
    const mark = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      if (hits.found() !== picker.none) marked.$ = hits.found();
    });

    await root.pipe(hits.inject()).createComputePipeline({ compute: mark }).initAsync();
    expect(recording.log.shaders.at(-1)).toMatch(/var<storage, read> \w+: u32/);
  });

  it('refuses a capacity it cannot index', () => {
    const { root, view, size } = setup();

    expect(() => picker.create(root, view, { capacity: 0, size, position })).toThrow(RangeError);
    expect(() => picker.create(root, view, { capacity: 2 ** 24 + 1, size, position })).toThrow(
      'picker.create: `capacity` takes a whole number from 1 to 2^24, got 16777217.',
    );

    const small = recordingRoot({ limits: { maxComputeWorkgroupsPerDimension: 4 } }).root;
    const near = cameras.orbit(small, { size, target: [0, 0, 0], distance: 5 });
    expect(() => picker.create(small, near, { capacity: 257, size, position })).toThrow(
      'The largest capacity it allows is 256.',
    );
  });
});
