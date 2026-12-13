import { d } from 'typegpu';
import { expect, expectTypeOf, it } from 'vitest';
import { type Frame } from '../src/frames.ts';
import { frames, readback, type Readback } from '../src/index.ts';
import { recordingRoot } from '../src/testing.ts';

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

function setup(options: readback.Options = {}, after?: (frame: Frame) => void) {
  const { root, log } = recordingRoot();
  const counts = root.createBuffer(d.arrayOf(d.u32, 4)).$usage('storage');
  counts.write([1, 2, 3, 4]);

  const probe = readback.create(root, counts, options);

  const loop = frames.create(root, (frame) => {
    probe.capture(frame);
    after?.(frame);
  });

  const copies = () => log.events.filter((e) => e === 'copy-buffer').length;

  return { root, counts, probe, loop, copies };
}

it('keeps the latest value at a rate when asked to', async () => {
  const { counts, probe, loop, copies } = setup({ hz: 10 });

  for (const time of [0, 0.05, 0.1, 0.15, 0.2]) {
    if (time === 0.2) counts.write([9, 9, 9, 9]);
    loop.run(time);
    await settle();
  }

  expect(copies()).toBe(3);
  expect(probe.latest).toEqual([9, 9, 9, 9]);
  expect(probe.latestFrame).toBe(4);
});

it('keeps its rate when frame times jitter, and copies every raw encoder', async () => {
  const { root, probe, loop, copies } = setup({ hz: 30 });

  let time = 0;
  for (let i = 0; i < 60; i++) {
    loop.run(time);
    time += i % 2 ? 0.0168 : 0.0165;
    await settle();
  }

  expect(copies()).toBe(30);

  for (let i = 0; i < 2; i++) {
    const encoder = root.createCommandEncoder();
    probe.capture(encoder);
    encoder.submit();
    probe.pump();
    await settle();
  }
  expect([copies(), probe.latestFrame]).toEqual([32, 1]);
});

it('skips a full staging ring and keeps a request pending until a slot frees', async () => {
  const { probe, loop, copies } = setup({ hz: 1000, staging: 2 });

  loop.run(0);
  loop.run(0.001); // both staging buffers are now mapping
  probe.request();
  loop.run(0.001); // skipped: nothing is free
  expect(copies()).toBe(2);

  await settle();
  loop.run(0.001); // the same time, so the rate isn't due; the request is
  expect(copies()).toBe(3);
  loop.run(0.002); // the rate alone fills the ring again
  expect(copies()).toBe(4);
  loop.run(0.003); // skipped with no request waiting
  expect(copies()).toBe(4);
});

it('copies once for each request or promise, at the next capture whose encoder submits', async () => {
  let mode: 'send' | 'drop' | 'early' = 'send';
  const { probe, loop, copies } = setup({}, (frame) => {
    probe.capture(frame); // a frame records one copy
    if (mode === 'early') frame.submit();
    if (mode !== 'send') throw new Error('recording failed');
  });

  loop.run(0);
  expect(copies()).toBe(0);
  probe.request();
  loop.run(1);
  loop.run(2);
  await settle();
  expect([copies(), probe.latestFrame, probe.take()]).toEqual([1, 1, [1, 2, 3, 4]]);

  const value = probe.next();
  mode = 'drop';
  expect(() => loop.run(3)).toThrow('recording failed');
  mode = 'early';
  expect(() => loop.run(3)).toThrow('recording failed');
  await expect(value).resolves.toEqual([1, 2, 3, 4]);
  expect(copies()).toBe(3);
});

it('retries a discarded copy at once, but keeps its rate after a reset', () => {
  let fail = true;
  const { probe, loop, copies } = setup({ hz: 10 }, () => {
    if (fail) throw new Error('recording failed');
  });

  for (const [time, reset, copied] of [
    [0, false, 2],
    [0.1, true, 3],
  ] as const) {
    fail = true;
    expect(() => loop.run(time)).toThrow('recording failed');
    fail = false;
    if (reset) probe.reset();
    loop.run(time + 0.02);
    expect(copies()).toBe(copied);
  }
});

it('never reuses a live encoder’s staging buffer in a nested or raw capture', async () => {
  const { root, probe, loop, copies } = setup({ staging: 2 }, () => {
    probe.request();
    probe.capture(root.createCommandEncoder());
    probe.request();
    frames.create(root, (frame) => probe.capture(frame)).run(0); // skipped: nothing is free
  });

  const first = probe.next();
  loop.run(0);
  expect(copies()).toBe(2);
  await expect(first).resolves.toEqual([1, 2, 3, 4]);
});

it('applies a reset with a frame at its submit, and keeps the copy made after it', async () => {
  const { root, counts, probe, loop } = setup();
  const old = probe.next();
  loop.run(0); // copies [1, 2, 3, 4]
  counts.write([5, 6, 7, 8]);
  probe.request();
  let fail = true;
  const resetting = frames.create(root, (frame) => {
    probe.reset(frame);
    probe.capture(frame);
    if (fail) throw new Error('dropped');
  });

  expect(() => resetting.run(0)).toThrow('dropped');
  fail = false;
  resetting.run(0);
  await settle();
  expect(probe.take()).toEqual([5, 6, 7, 8]);
  loop.run(1); // the promise whose copy the reset dropped waits for this capture
  await expect(old).resolves.toEqual([5, 6, 7, 8]);
  frames.create(root, (frame) => probe.reset(frame)).run(0); // without an encoder
  expect(probe.latest).toBeUndefined();
});

it('reads buffers and ranges together from a raw encoder, once pumped', async () => {
  const { root, log } = recordingRoot();
  const count = root.createBuffer(d.u32, 3);
  const position = root.createBuffer(d.vec3f, d.vec3f(1, 2, 3));
  const source = root.createBuffer(d.arrayOf(d.f32, 4), [1, 2, 3, 4]);
  const row = { source, as: Float32Array, offset: 4, size: 8 };
  const probe = readback.batch(root, { count, position, row }, { staging: 1 });
  expectTypeOf(probe).toEqualTypeOf<
    Readback<{ count: number; position: d.v3f; row: Float32Array<ArrayBuffer> }>
  >();

  const first = probe.next();
  probe.capture(root.createCommandEncoder());
  expect(() => probe.capture(root.createCommandEncoder())).toThrow(/pump/);
  probe.pump('discarded');
  const encoder = root.createCommandEncoder();
  probe.capture(encoder);
  encoder.submit();
  await settle();
  expect(probe.latest).toBeUndefined();
  probe.pump();
  const held = await first;
  expect(probe.latestFrame).toBe(1);

  source.write([5, 6, 7, 8]);
  const second = probe.next();
  frames.create(root, (frame) => probe.capture(frame)).run(0);
  expect((await second).row).toEqual(new Float32Array([6, 7]));
  expect(held).toEqual({ count: 3, position: d.vec3f(1, 2, 3), row: new Float32Array([2, 3]) });
  expect(log.events.filter((e) => e === 'copy-buffer')).toHaveLength(9);
});

it('rejects pending and future reads on destroy and stops capturing', async () => {
  const { probe, loop, copies } = setup({ hz: 10 });

  const captured = probe.next();
  loop.run(0);
  const waiting = probe.next();
  probe.destroy();

  await expect(captured).rejects.toThrow('The readback was destroyed.');
  await expect(waiting).rejects.toThrow('The readback was destroyed.');
  await expect(probe.next()).rejects.toThrow('The readback was destroyed.');
  loop.run(1);
  expect(copies()).toBe(1);
});

it('fails the reads of a copy whose decode throws, and frees its staging buffer', async () => {
  const { root } = recordingRoot();
  const counts = root.createBuffer(d.u32).$usage('storage');
  let broken = true;

  const probe = readback.create(root, counts, {
    staging: 1,
    decode: (count) => {
      if (broken) throw new Error('bad count');
      return count;
    },
  });

  const loop = frames.create(root, (frame) => probe.capture(frame));

  const first = probe.next();
  loop.run(0);
  await expect(first).rejects.toThrow('bad count');

  broken = false;
  const second = probe.next();
  loop.run(1);
  await expect(second).resolves.toBe(0);
});

it('hands each value over once and forgets the latest value on reset', async () => {
  const { counts, probe, loop } = setup({ hz: 10 });

  expect(probe.take()).toBeUndefined();
  loop.run(0);
  await settle();
  expect(probe.take()).toEqual([1, 2, 3, 4]);
  expect(probe.take()).toBeUndefined();

  loop.run(0.1);
  await settle();
  probe.reset(); // with a value not yet taken
  expect([probe.latest, probe.latestFrame, probe.take()]).toEqual([undefined, -1, undefined]);
  counts.write([0, 0, 0, 0]);
  loop.run(0.2);
  await settle();
  expect(probe.take()).toEqual([0, 0, 0, 0]);
  expect(probe.take()).toBeUndefined();
});

it('types a read as the buffer’s value, or as what decode returns', () => {
  const { root } = recordingRoot();
  const counts = root.createBuffer(d.arrayOf(d.u32, 4)).$usage('storage');

  expectTypeOf(readback.create(root, counts)).toEqualTypeOf<Readback<number[]>>();
  expectTypeOf(readback.create(root, counts, { decode: (values) => values.length })).toEqualTypeOf<
    Readback<number>
  >();

  // @ts-expect-error without decode, a read is the buffer's value
  const wrong: Readback<string> = readback.create(root, counts);
  void wrong;

  expectTypeOf(readback.create(root, counts, { bytes: true })).toEqualTypeOf<
    Readback<ArrayBuffer>
  >();
  expectTypeOf(
    readback.create(root, counts, { bytes: true, decode: (bytes) => bytes.byteLength }),
  ).toEqualTypeOf<Readback<number>>();
  // @ts-expect-error without decode, a read of bytes is an ArrayBuffer
  readback.create<typeof counts.dataType, string>(root, counts, { bytes: true });
  // @ts-expect-error the same, whatever the result is assigned to
  const bytes: Readback<string> = readback.create(root, counts, { bytes: true });
  void bytes;

  // Options declared with their own type, as a wrapper forwards them
  const declared: readback.BytesOptions = { bytes: true };
  expectTypeOf(readback.create(root, counts, declared)).toEqualTypeOf<Readback<ArrayBuffer>>();
  const unsure: readback.BytesOptions<string> = { bytes: true, decode: () => '' };
  // @ts-expect-error a decode the type leaves optional can't promise a string
  readback.create(root, counts, unsure);
});

it('rejects a ring without staging buffers, and a rate of zero', () => {
  const { root } = recordingRoot();
  const counts = root.createBuffer(d.u32).$usage('storage');

  expect(() => readback.create(root, counts, { staging: 0 })).toThrow(RangeError);
  expect(() => readback.create(root, counts, { hz: 0 })).toThrow(RangeError);
  expect(() => readback.create(root, counts, { bytes: true, offset: 2 })).toThrow(RangeError);
  expect(() => readback.create(root, counts, { bytes: true, size: 8 })).toThrow(RangeError);
  const usage = GPUBufferUsage.COPY_SRC;
  const short = root.createBuffer(
    d.arrayOf(d.u16, 3),
    root.device.createBuffer({ size: 6, usage }),
  );
  expect(() => readback.create(root, short)).toThrow('6-byte buffer');
  const rows = root.createBuffer(d.arrayOf(d.u32, 4));
  expect(() => readback.create(root, rows, { as: Float64Array, offset: 4, size: 8 })).toThrow(
    RangeError,
  );
  expect(() => readback.batch(root, {})).toThrow(RangeError);
  // @ts-expect-error a range names its typed array
  expect(() => readback.batch(root, { rows: { source: rows, offset: 2 } })).toThrow(RangeError);
});

it('reads bytes without decoding the schema, through a decode of its own, or a range', async () => {
  const { root } = recordingRoot();
  const counts = root.createBuffer(d.arrayOf(d.u32, 4)).$usage('storage');
  counts.write([1, 2, 3, 4]);

  const raw = readback.create(root, counts, { bytes: true });
  const words = readback.create(root, counts, {
    bytes: true,
    staging: 1,
    decode: (bytes) => new Uint32Array(bytes).slice(2),
  });
  const middle = readback.create(root, counts, { bytes: true, staging: 1, offset: 4, size: 8 });
  expectTypeOf(raw.latest).toEqualTypeOf<ArrayBuffer | undefined>();
  expectTypeOf(words.latest).toEqualTypeOf<Uint32Array<ArrayBuffer> | undefined>();

  const loop = frames.create(root, (frame) => {
    raw.capture(frame);
    words.capture(frame);
    middle.capture(frame);
  });
  raw.request();
  words.request();
  middle.request();
  loop.run(0);
  await settle();
  counts.write([5, 6, 7, 8]);
  words.request(); // its one staging buffer is free again once decode returns
  loop.run(1);
  await settle();

  expect([...new Uint32Array(raw.latest!)]).toEqual([1, 2, 3, 4]);
  expect([...words.latest!]).toEqual([7, 8]);
  // Its staging buffer holds only the range
  expect([...new Uint32Array(middle.latest!)]).toEqual([2, 3]);
});
