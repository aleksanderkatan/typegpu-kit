import type { TgpuCommandEncoder, TgpuRoot } from 'typegpu';

export { animate, type AnimateOptions, type Animation, type Schedule } from './animate.ts';

/** Says whether an encoder's commands were submitted or abandoned. */
export type Outcome = 'submitted' | 'discarded';

/**
 * Represents one frame being recorded. Each `run` creates a separate object, so modules can
 * compare frames by identity. Frames from `create` provide `onSettle`.
 */
export interface Frame {
  /**
   * Records commands for submission after the recorder returns. `submit()` replaces this encoder.
   * Read it at each call instead of keeping it, and let the frame submit it.
   */
  readonly encoder: TgpuCommandEncoder;
  /** Reports seconds since the first completed frame. */
  readonly time: number;
  /** Reports seconds since the previous completed frame. The first frame has a `dt` of zero. */
  readonly dt: number;
  /** Counts frames completed before this one. */
  readonly index: number;
  /**
   * Calls `callback` in registration order when the frame finishes, even if idle. Drops it on
   * failure. Register only while recording. Create the callback outside the frame to avoid allocating.
   */
  afterSubmit(callback: () => void): void;
  /**
   * Reports the next submit or discard once. A frame that finishes without reading `encoder` has
   * nothing to discard, so it reports `'submitted'`.
   */
  onSettle?(callback: (outcome: Outcome) => void): void;
  /**
   * Submits the current encoder, if any. The next read creates another encoder. End every pass
   * first, because an open pass invalidates the command buffer.
   * Only the program's recorder should call this. Throws unless this frame is recording. Does
   * nothing after the loop is destroyed.
   */
  submit(): void;
}

export interface Frames extends Disposable {
  /**
   * Runs one tick. Only reading `encoder` creates an encoder to submit. Requires finite, nondecreasing
   * `seconds`. Throws for an invalid time, a nested frame or an asynchronous recorder. Returns
   * false if the loop is destroyed before or during recording. Runs all callbacks due. If
   * any throw, a submitted frame still counts. Rethrows the one error, or all in an `AggregateError`.
   */
  run(seconds: number): boolean;
  /**
   * Reports the `seconds` of the last completed frame, or undefined before the first. Another
   * animation on this loop continues from this time.
   */
  readonly seconds: number | undefined;
  /** Stops future submissions and keeps borrowed resources alive. Also `[Symbol.dispose]`. */
  destroy(): void;
}

/**
 * Reads the encoder of a frame at the call, or takes an encoder as it is, for a recording method
 * that accepts either.
 *
 * @param target a frame or an encoder
 * @returns the encoder to record into now
 */
export const encoderOf = (target: Frame | TgpuCommandEncoder): TgpuCommandEncoder =>
  'encoder' in target ? target.encoder : target;

/** Stands for no `dt`: long enough for any easing to arrive. */
const AT_ONCE = 1e9;

/**
 * Picks the seconds a recording method eases by: its `dt` option, else the frame's, else, with an
 * encoder alone, a step long enough for any easing to arrive.
 *
 * @param target a frame or an encoder
 * @param dt the method's `dt` option
 * @returns the seconds to ease by
 */
export const dtOf = (target: Frame | TgpuCommandEncoder, dt?: number): number =>
  dt ?? ('encoder' in target ? target.dt : AT_ONCE);

type Recorder = (frame: Required<Frame>) => void;

/**
 * Runs a synchronous recorder with a clock. Borrows the root and creates an encoder on demand.
 *
 * @submits always each encoder you use, at `frame.submit()` or when your recorder returns
 * @param record your frame, recorded into each frame's encoder
 * @returns a loop you `run` with each frame's time and destroy
 */
export function create(root: TgpuRoot, record: Recorder): Frames {
  let origin: number | undefined;
  let previous: number | undefined;
  let completed = 0;
  let running = false;
  let recording: Frame | undefined;
  let encoder: TgpuCommandEncoder | undefined;
  let destroyed = false;
  const pending: (() => void)[] = [];
  const settling: ((outcome: Outcome) => void)[] = [];
  const errors: unknown[] = [];

  const callAll = <A extends unknown[]>(callbacks: ((...args: A) => void)[], ...args: A) => {
    for (const callback of callbacks) {
      try {
        callback(...args);
      } catch (error) {
        errors.push(error);
      }
    }
    callbacks.length = 0;
  };

  const settle = (outcome: Outcome) => {
    const active = recording;
    recording = undefined; // its callbacks can't record
    encoder = undefined;
    callAll(settling, outcome);
    recording = active;
  };

  const recordingOf = (time: number, dt: number, index: number) => {
    const check = (method: string) => {
      if (frame !== recording) {
        throw new Error(`${method} can only be called while its frame is recording.`);
      }
    };
    const frame: Required<Frame> = {
      time,
      dt,
      index,

      get encoder() {
        check('encoder');
        return (encoder ??= root.createCommandEncoder());
      },

      afterSubmit(callback) {
        check('afterSubmit');
        pending.push(callback);
      },

      onSettle(callback) {
        check('onSettle');
        settling.push(callback);
      },

      submit() {
        check('submit');
        if (destroyed) return;
        let outcome: Outcome = 'discarded';
        try {
          encoder?.submit();
          outcome = 'submitted';
        } finally {
          settle(outcome);
        }
      },
    };
    return frame;
  };

  const destroy = () => {
    destroyed = true;
  };

  return {
    run(seconds) {
      if (destroyed) return false;
      if (running) throw new Error('A frame cannot be recorded inside another frame.');
      if (!Number.isFinite(seconds) || (previous !== undefined && seconds < previous)) {
        throw new RangeError(`Frame time must be finite and nondecreasing, got ${seconds}.`);
      }

      running = true;
      let finished = false;
      try {
        const time = seconds - (origin ?? seconds);
        const dt = seconds - (previous ?? seconds);
        const frame = recordingOf(time, dt, completed);
        recording = frame;
        const result: unknown = record(frame);

        if (typeof (result as PromiseLike<unknown> | undefined)?.then === 'function') {
          throw new TypeError('Frame recorders must be synchronous; prepare async work first.');
        }

        if (!destroyed) {
          frame.submit();
          recording = undefined;
          origin ??= seconds;
          previous = seconds;
          completed += 1;
          callAll(pending);
          finished = true;
        }
      } catch (error) {
        errors.push(error);
      }

      recording = undefined;
      settle('discarded');
      running = false;
      pending.length = 0;
      if (errors.length > 0) {
        const thrown = errors.splice(0);
        throw thrown.length === 1 ? thrown[0] : new AggregateError(thrown, 'A frame failed.');
      }

      return finished;
    },

    get seconds() {
      return previous;
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}
