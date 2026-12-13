import {
  d,
  readFromArrayBuffer,
  type TgpuBuffer,
  type TgpuCommandEncoder,
  type TgpuRoot,
} from 'typegpu';
import { cadence } from './clock.ts';
import { onSettle } from './encoderSubmit.ts';
import type { Frame, Outcome } from './frames.ts';
import { staging } from './staging.ts';

export interface Options {
  /**
   * Sets the number of staging buffers. Must be an integer above 0. Captures are skipped while all
   * buffers are mapping. Default 3.
   */
  readonly staging?: number;
  /**
   * Also captures for `latest` this many times per second on average, in the frame closest to each
   * tick. An encoder alone has no clock, so each of its captures is due. Without a rate, only
   * `next()` and `request` cause captures. Default none.
   */
  readonly hz?: number;
}

export interface DecodeOptions<S extends d.AnyWgslData, T> extends Options {
  /**
   * Converts the source buffer value, read by its schema, to the value returned by `next` and
   * `latest`, such as a candidate index or `null`. If it throws, reads for that copy fail with the
   * error.
   * @cpu
   */
  readonly decode: (value: d.Infer<S>) => T;
}

interface Range {
  /** Copies from this many bytes into the buffer, a multiple of 4. Default 0. */
  readonly offset?: number;
  /** Copies this many bytes, a multiple of 4. Default the rest of the buffer after `offset`. */
  readonly size?: number;
}

interface ArrayType {
  readonly BYTES_PER_ELEMENT: number;
  new (buffer: ArrayBuffer): ArrayBufferView;
}

export interface TypedOptions<A extends ArrayType> extends Options, Range {
  /** Reads a new typed array. Both byte counts must also be multiples of its element size. */
  readonly as: A;
}

export interface BytesOptions<T = ArrayBuffer> extends Options, Range {
  /** Reads the copied bytes without decoding them through the buffer's schema. */
  readonly bytes: true;
  /**
   * Converts the copied bytes to the value returned by `next` and `latest`, such as typed arrays of
   * your own. The bytes are valid only during the call, so copy what you keep. If it throws, reads
   * for that copy fail with the error. Required for a result other than an `ArrayBuffer`. Default a
   * copy of the bytes.
   * @cpu
   */
  readonly decode?: (bytes: ArrayBuffer) => T;
}

export interface Readback<T> extends Disposable {
  /** Reports the latest value read, or undefined before the first read and after `reset`. */
  readonly latest: T | undefined;
  /** Gives the frame index or zero-based raw encoder number for `latest`, or -1 before a read. */
  readonly latestFrame: number;
  /**
   * Returns `latest` once per completed copy, then undefined until the next copy completes. Each
   * value goes to one caller. Callers sharing a readback split the values between them.
   */
  take(): T | undefined;
  /**
   * Returns a promise for the value from the next capture, and requests that capture. Promises
   * asked for before one capture share its copy. Rejects if mapping fails or the reader is
   * destroyed first. Waits indefinitely without a capture. In a coroutine, wait with
   * `yield* coroutines.until(probe.next())`.
   */
  next(): Promise<T>;
  /**
   * Requests a copy at the next capture for `latest` and `take()`, without a promise. Use for
   * buffers written on demand, such as a tap pick. If all staging buffers are mapping, keeps the
   * request for the next capture.
   */
  request(): void;
  /**
   * Records a copy when a `next()` is waiting, a request is pending or the capture rate is due. Maps
   * the copy after submission. Call after the pass that writes the buffer. A second call in the
   * same frame does nothing.
   */
  capture(frame: Frame | TgpuCommandEncoder): void;
  /** Maps a raw encoder's capture after you submit it. Pass `'discarded'` to retry its reads. */
  pump(outcome?: Outcome): void;
  /**
   * Clears `latest` and discards results from copies already recorded, such as after resetting the
   * source buffer. Reads waiting on those copies move to the next capture. With a frame, applies
   * when its encoder submits and keeps copies recorded after the reset.
   */
  reset(frame?: Frame): void;
  /** Destroys the staging buffers and rejects the reads still waiting. */
  destroy(): void;
}

interface Reader<T> {
  resolve(value: T): void;
  reject(error: unknown): void;
}

interface Copy<T> {
  sequence: number;
  frame: number;
  /** Keeps a request pending if the frame that captured it never submits. */
  requested: boolean;
  readonly readers: Reader<T>[];
}

const destroyedError = () => new Error('The readback was destroyed.');

/**
 * Copies a buffer, or a range of its bytes, to the CPU without stalling, using a ring of staging
 * buffers. Records one copy per capture. Throws unless `staging` is an integer above 0, `hz`, when
 * set, is finite and above 0, and `offset` and `size` are multiples of 4 that fit the buffer.
 *
 * @owns 3 buffers: staging buffers mapped in turn, as many as `staging`, each the size of the copy
 * @records one copy per source and one map after submit, even for a batch
 * @param source the buffer it copies
 * @returns a reader you capture into and destroy
 */
export function create<S extends d.AnyWgslData, A extends ArrayType>(
  root: TgpuRoot,
  source: TgpuBuffer<S>,
  options: TypedOptions<A>,
): Readback<InstanceType<A>>;
export function create<S extends d.AnyWgslData>(
  root: TgpuRoot,
  source: TgpuBuffer<S>,
  options: BytesOptions,
): Readback<ArrayBuffer>;
export function create<S extends d.AnyWgslData, T>(
  root: TgpuRoot,
  source: TgpuBuffer<S>,
  options: BytesOptions<T> & { readonly decode: (bytes: ArrayBuffer) => T },
): Readback<T>;
export function create<S extends d.AnyWgslData, T>(
  root: TgpuRoot,
  source: TgpuBuffer<S>,
  options: DecodeOptions<S, T>,
): Readback<T>;
export function create<S extends d.AnyWgslData>(
  root: TgpuRoot,
  source: TgpuBuffer<S>,
  options?: Options & { readonly bytes?: false },
): Readback<d.Infer<S>>;
export function create(
  root: TgpuRoot,
  source: Source,
  options: Options & Reading = {},
): Readback<unknown> {
  const { size, record, read } = partOf(root, source, options);
  return createReader(root, size, options, record, read);
}

type Source = TgpuBuffer<d.AnyWgslData>;

interface Reading extends Range {
  readonly as?: ArrayType;
  readonly bytes?: boolean;
  readonly decode?: (value: never) => unknown;
}

/** One source's share of a staging buffer, which starts at byte `at`. */
function partOf(root: TgpuRoot, source: Source, options: Reading, at = 0) {
  const { as, bytes, decode } = options;
  const length = d.sizeOf(source.dataType);
  const padded = Math.ceil(length / 4) * 4;
  const { offset = 0, size = (as ? length : padded) - offset } = options;
  // A buffer you wrap can end before the padding
  const held = padded === length ? length : Math.min(padded, root.unwrap(source).size);
  const unit = Math.max(4, as?.BYTES_PER_ELEMENT ?? 4);
  if (offset % unit !== 0 || size % unit !== 0 || offset < 0 || size <= 0 || offset + size > held) {
    throw new RangeError(
      `A readback's offset and size must be multiples of ${unit} bytes and fit in the ${held}-byte buffer. Got offset ${offset} and size ${size}.`,
    );
  }

  return {
    size,
    record(encoder: GPUCommandEncoder, staged: GPUBuffer) {
      encoder.copyBufferToBuffer(root.unwrap(source), offset, staged, at, size);
    },
    read(mapped: ArrayBuffer): unknown {
      if (as) return new as(mapped.slice(at, at + size));
      if (bytes && !decode) return mapped.slice(0);
      const own = at > 0 ? mapped.slice(at, at + size) : mapped;
      const value = bytes ? own : readFromArrayBuffer(own, source.dataType);
      return decode ? decode(value as never) : value;
    },
  };
}

type Entry = Source | (Range & { readonly source: Source; readonly as: ArrayType });
type Values<B> = {
  [K in keyof B]: B[K] extends TgpuBuffer<infer S>
    ? d.Infer<S>
    : B[K] extends { as: infer A extends ArrayType }
      ? InstanceType<A>
      : never;
};

/**
 * Reads named buffers together, through one staging buffer and one map. A buffer gives its schema
 * value and a range with `as` gives a typed array.
 *
 * @param sources the buffers and typed ranges to copy
 * @returns a reader you capture into and destroy
 */
export function batch<B extends Record<string, Entry>>(
  root: TgpuRoot,
  sources: B,
  options: Options = {},
): Readback<Values<B>> {
  let size = 0;
  const parts = Object.entries(sources).map(([name, entry]) => {
    const part =
      'source' in entry ? partOf(root, entry.source, entry, size) : partOf(root, entry, {}, size);
    size += part.size;
    return { name, ...part };
  });
  if (size === 0) throw new RangeError('A readback batch needs at least one buffer.');

  return createReader(
    root,
    size,
    options,
    (encoder, staged) => {
      for (const part of parts) part.record(encoder, staged);
    },
    (mapped) =>
      Object.fromEntries(parts.map(({ name, read }) => [name, read(mapped)])) as Values<B>,
  );
}

function createReader<T>(
  root: TgpuRoot,
  size: number,
  options: Options,
  record: (encoder: GPUCommandEncoder, staged: GPUBuffer) => void,
  decode: (mapped: ArrayBuffer) => T,
): Readback<T> {
  const { staging: slots = 3, hz } = options;
  if (!Number.isInteger(slots) || slots < 1) {
    throw new RangeError(`staging must be an integer above 0, got ${slots}.`);
  }
  const rate = hz === undefined ? undefined : cadence({ hz });

  let latest: T | undefined;
  let latestFrame = -1;
  let latestSequence = -1;
  let takenSequence = -1;
  let sequence = 0;
  // The first copy recorded after the last reset, and after one waiting for its submit
  let valid = 0;
  let resetting = 0;
  let requested = false;
  // Whether a scheduled copy was discarded, so the next capture is due early
  let retry = false;
  let destroyed = false;
  // Count frame time even when captures are skipped
  let counted = 0;

  // Promises wait here until a capture. Unsubmitted copies return their readers here
  const waiting: Reader<T>[] = [];

  const copies = Array.from({ length: slots }, (): Copy<T> => ({
    sequence: -1,
    frame: -1,
    requested: false,
    readers: [],
  }));

  const handBack = (copy: Copy<T>) => {
    for (let i = 0; i < copy.readers.length; i++) waiting.push(copy.readers[i]);
    copy.readers.length = 0;
  };

  const ring = staging(root, {
    size,
    slots,
    record,

    read(i, mapped) {
      const copy = copies[i];
      if (copy.sequence < valid) return;

      const value = decode(mapped);
      if (destroyed || copy.sequence < valid) return;
      if (copy.sequence > latestSequence) {
        latest = value;
        latestFrame = copy.frame;
        latestSequence = copy.sequence;
      }

      for (let k = 0; k < copy.readers.length; k++) copy.readers[k].resolve(value);
      copy.readers.length = 0;
    },

    failed(i, error) {
      const copy = copies[i];
      for (let k = 0; k < copy.readers.length; k++) copy.readers[k].reject(error);
      copy.readers.length = 0;
    },

    dropped(i) {
      const copy = copies[i];
      handBack(copy);
      // A copy from before a reset was not going to count, so there is nothing to recapture
      if (copy.sequence < valid) return;
      if (copy.requested) requested = true;
      retry = rate !== undefined;
    },
  });

  const reset = (outcome: Outcome = 'submitted') => {
    if (outcome === 'discarded') return;
    valid = resetting;
    retry = false;
    latest = undefined;
    latestFrame = -1;
    for (const copy of copies) if (copy.sequence < valid) handBack(copy);
  };

  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    ring.destroy();
    const error = destroyedError();
    for (const reader of waiting) reader.reject(error);
    waiting.length = 0;
    for (const copy of copies) {
      for (const reader of copy.readers) reader.reject(error);
      copy.readers.length = 0;
    }
  };

  return {
    get latest() {
      return latest;
    },

    get latestFrame() {
      return latestFrame;
    },

    take() {
      if (latest === undefined || takenSequence === latestSequence) return undefined;
      takenSequence = latestSequence;
      return latest;
    },

    next() {
      if (destroyed) return Promise.reject(destroyedError());
      return new Promise<T>((resolve, reject) => {
        waiting.push({ resolve, reject });
      });
    },

    request() {
      requested = true;
    },

    capture(frame) {
      if (destroyed) return;
      const i = ring.take(frame);
      if (i < 0) return;

      let scheduled = rate !== undefined;
      if (rate && 'encoder' in frame) {
        scheduled = rate.due(Math.max(0, frame.time - counted));
        counted = frame.time;
      }
      if (!scheduled && !retry && !requested && waiting.length === 0) return;

      ring.copy(frame, i);
      const copy = copies[i];
      copy.sequence = sequence++;
      copy.frame = ring.index;
      copy.requested = requested;
      requested = retry = false;

      for (let k = 0; k < waiting.length; k++) copy.readers.push(waiting[k]);
      waiting.length = 0;
    },

    pump: ring.pump,

    reset(frame) {
      resetting = sequence;
      if (frame) onSettle(frame, reset);
      else reset();
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}
