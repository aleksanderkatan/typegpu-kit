import type { TgpuCommandEncoder } from 'typegpu';
import { describe, expect, it, vi } from 'vitest';
import { onSettle } from '../src/encoderSubmit.ts';
import { type Frame } from '../src/frames.ts';
import { frames } from '../src/index.ts';
import { recordingRoot } from '../src/testing.ts';

const refuses = (frame: Required<Frame>) => {
  const uses = [
    () => frame.encoder,
    () => frame.submit(),
    () => frame.onSettle(() => {}),
    () => frame.afterSubmit(() => {}),
  ];
  for (const use of uses) expect(use).toThrow('while its frame is recording');
};

describe('frames.create', () => {
  it('submits one encoder per frame that reads it, and advances the clock on idle ones too', () => {
    const { root, log } = recordingRoot();
    const seen: Pick<Frame, 'time' | 'dt' | 'index'>[] = [];
    const loop = frames.create(root, (frame) => {
      seen.push({ time: frame.time, dt: frame.dt, index: frame.index });
      if (frame.index !== 1) frame.encoder.beginComputePass().end();
    });

    for (const time of [10, 10.5, 11.25]) expect(loop.run(time)).toBe(true);

    expect(log.submissions).toBe(2);
    expect(seen).toEqual([
      { time: 0, dt: 0, index: 0 },
      { time: 0.5, dt: 0.5, index: 1 },
      { time: 1.25, dt: 0.75, index: 2 },
    ]);
  });

  it('rejects nested frames and time running backwards', () => {
    const { root } = recordingRoot();
    const loop = frames.create(root, () => {
      expect(() => loop.run(3)).toThrow('inside another frame');
    });
    loop.run(2);
    expect(() => loop.run(1)).toThrow(RangeError);
    expect(() => loop.run(Number.NaN)).toThrow(RangeError);
  });

  it.each<[string, (encoder: TgpuCommandEncoder) => unknown]>([
    ['synchronous', () => Promise.resolve()],
    [
      'record failed',
      () => {
        throw new Error('record failed');
      },
    ],
    [
      'submit failed',
      (encoder) => {
        vi.spyOn(encoder, 'submit').mockImplementation(() => {
          throw new Error('submit failed');
        });
      },
    ],
  ])('discards a frame that throws “%s”, then counts the next one', (message, fail) => {
    const { root, log } = recordingRoot();
    const calls: string[] = [];
    let failing = true;
    const loop = frames.create(root, (frame) => {
      frame.onSettle((outcome) => calls.push(`${frame.index} ${outcome}`));
      frame.afterSubmit(() => calls.push('finished'));
      const { encoder } = frame;
      if (failing) return fail(encoder) as void;
    });

    expect(() => loop.run(0)).toThrow(message);
    expect([calls, loop.seconds, log.submissions]).toEqual([['0 discarded'], undefined, 0]);
    failing = false;
    expect(loop.run(1)).toBe(true);
    expect(calls).toEqual(['0 discarded', '0 submitted', 'finished']);
  });

  it('submits nothing once destroyed in a recorder, but counts a frame whose hook destroys it', () => {
    const { root, log } = recordingRoot();
    const settled = vi.fn();
    const recorded = frames.create(root, (frame) => {
      frame.onSettle(settled);
      void frame.encoder;
      recorded.destroy();
    });
    expect([recorded.run(0), recorded.run(1), log.submissions]).toEqual([false, false, 0]);
    expect(settled.mock.calls).toEqual([['discarded']]);

    const sent = frames.create(root, (frame) => frame.onSettle(() => sent.destroy()));
    expect([sent.run(0), sent.seconds, sent.run(1)]).toEqual([true, 0, false]);
  });

  it('throws what a settling hook throws, beside the recorder’s own error', () => {
    const loop = frames.create(recordingRoot().root, (frame) => {
      frame.onSettle(() => {
        throw new Error('hook');
      });
      throw new Error('recorder');
    });
    expect(() => loop.run(0)).toThrow(
      expect.objectContaining({ errors: [new Error('recorder'), new Error('hook')] }),
    );
  });

  it('runs every after-submit callback after the last submit before rethrowing, and still counts', () => {
    const { root, log } = recordingRoot();
    const calls: string[] = [];
    const loop = frames.create(root, (frame) => {
      if (frame.index > 0) return;
      for (const name of ['first', 'second']) {
        frame.afterSubmit(() => {
          calls.push(`${name} ${log.submissions}`);
          throw new Error(name);
        });
      }
      frame.encoder.beginComputePass().end();
      frame.submit();
      frame.encoder.beginComputePass().end();
    });

    expect(() => loop.run(0)).toThrow(AggregateError);
    expect(loop.run(1)).toBe(true);
    expect(calls).toEqual(['first 2', 'second 2']);
  });
});

describe('frame.submit', () => {
  it('sends what is recorded so far into a fresh encoder, and keeps it when the frame fails', () => {
    const { root, log } = recordingRoot();
    const calls: string[] = [];
    let fail = true;
    const loop = frames.create(root, (frame) => {
      const first = frame.encoder;
      first.beginComputePass().end();
      frame.onSettle((outcome) => calls.push(`first ${outcome}`));
      frame.submit();
      if (!fail) return; // no empty command buffer follows
      expect(frame.encoder).not.toBe(first);
      frame.onSettle((outcome) => calls.push(`second ${outcome}`));
      throw new Error('recording failed');
    });

    expect(() => loop.run(0)).toThrow('recording failed');
    expect(calls).toEqual(['first submitted', 'second discarded']);
    fail = false;
    loop.run(0);
    expect(log.events).toEqual([0, 1].flatMap(() => ['begin-compute', 'end-compute', 'submit']));
  });

  it('refuses a kept frame and calls from a settling hook', () => {
    const { root, log } = recordingRoot();
    const kept: Required<Frame>[] = [];
    const loop = frames.create(root, (frame) => {
      kept.forEach(refuses);
      kept.push(frame);
      frame.onSettle(() => refuses(frame));
    });
    loop.run(0);
    loop.run(1);
    expect(log.submissions).toBe(0);
  });
});

it('settles a custom frame through afterSubmit, and an encoder alone at once', () => {
  const { root } = recordingRoot();
  const encoder = root.createCommandEncoder();
  const hooks: (() => void)[] = [];
  const custom: Frame = {
    encoder,
    time: 0,
    dt: 0,
    index: 0,
    afterSubmit: (callback) => void hooks.push(callback),
    submit: () => encoder.submit(),
  };
  const settled = vi.fn();
  onSettle(custom, settled);
  expect(settled).not.toHaveBeenCalled();
  expect(hooks).toEqual([settled]); // the callback itself, so a steady frame allocates nothing
  onSettle(encoder, settled);
  expect(settled.mock.calls).toEqual([[]]);
});
