import { d, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import { onSettle } from './encoderSubmit.ts';
import { encoderOf, type Frame, type Outcome } from './frames.ts';

type Target = Frame | TgpuCommandEncoder;

interface StagingOptions {
  /** Sets each staging buffer's size in bytes, a multiple of 4. */
  readonly size: number;
  readonly slots: number;
  /** Records what fills the first `size` bytes of a staging buffer. */
  readonly record: (encoder: GPUCommandEncoder, staged: GPUBuffer, size: number) => void;
  /** Receives slot `i`'s bytes, valid only until it returns and the slot is free again. */
  readonly read: (i: number, mapped: ArrayBuffer) => void;
  /** Receives a mapping rejection or an error from `read` for slot `i`, unless destroyed. */
  readonly failed: (i: number, error: unknown) => void;
  /** Reports a slot whose copy was never submitted. Default none. */
  readonly dropped?: (i: number) => void;
}

/** Copies into staging buffers in turn, and maps each once its encoder submits. */
export function staging(root: TgpuRoot, options: StagingOptions) {
  const { size, slots, record, read, failed, dropped } = options;
  const busy = new Uint8Array(slots);
  const sizes = new Float64Array(slots);
  // The frame or encoder that holds each copied slot until it settles
  const owners: (Target | undefined)[] = Array.from({ length: slots }, () => undefined);
  let taken: Target | undefined;
  let index = -1;
  let raws = 0;
  // The slot `pump` settles, and the one a custom frame without `onSettle` may have abandoned
  let manual = -1;
  let silent = -1;
  let destroyed = false;

  // MAP_READ permits only COPY_DST alongside it. Allocate all buffers at setup so steady frames
  // create nothing
  const buffers = Array.from({ length: slots }, () =>
    root.unwrap(root.createBuffer(d.arrayOf(d.u32, size / 4)).$addFlags(GPUBufferUsage.MAP_READ)),
  );

  const settles = buffers.map((buffer, i) => {
    const unmap = () => {
      if (destroyed) return;
      try {
        read(i, buffer.getMappedRange(0, sizes[i]));
      } catch (error) {
        failed(i, error);
      } finally {
        if (!destroyed) buffer.unmap();
        busy[i] = 0;
      }
    };

    const reject = (error: unknown) => {
      if (destroyed) return; // destroying a buffer rejects its pending map
      busy[i] = 0;
      failed(i, error);
    };

    return (outcome: Outcome = 'submitted') => {
      if (destroyed || !owners[i]) return; // an abandoned frame that finished after all
      owners[i] = undefined;
      if (manual === i) manual = -1;
      if (silent === i) silent = -1;
      if (outcome === 'submitted') {
        buffer.mapAsync(GPUMapMode.READ, 0, sizes[i]).then(unmap, reject);
      } else {
        busy[i] = 0;
        dropped?.(i);
      }
    };
  });

  return {
    /** The last taken frame's index, or how many raw encoders came before the last one. */
    get index() {
      return index;
    },

    /** Returns a free slot, or -1 while all are mapping or when this frame already took one. */
    take(target: Target) {
      if (destroyed || target === taken || owners.includes(target)) return -1;
      if ('encoder' in target) {
        // A custom frame that never finished can't report it, so the next one does
        if (silent >= 0 && !target.onSettle) settles[silent]('discarded');
        index = target.index;
      } else {
        if (manual >= 0) {
          throw new Error("Call pump() after submit or pump('discarded') before capturing again.");
        }
        index = raws++;
      }
      taken = target;
      return busy.indexOf(0);
    },

    /** Fills slot `i` with `bytes` bytes and reads it after the submit. */
    copy(target: Target, i: number, bytes = size) {
      record(root.unwrap(encoderOf(target)), buffers[i], bytes);
      sizes[i] = bytes;
      busy[i] = 1;
      owners[i] = target;
      if (!('encoder' in target)) {
        manual = i;
        return;
      }
      if (!target.onSettle) silent = i;
      onSettle(target, settles[i]);
    },

    /** Settles the copy on a raw encoder. */
    pump(outcome?: Outcome) {
      if (manual >= 0) settles[manual](outcome);
    },

    destroy() {
      destroyed = true;
      for (const buffer of buffers) buffer.destroy();
    },
  };
}
