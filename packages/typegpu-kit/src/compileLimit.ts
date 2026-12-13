import type { BindingsOptions } from './pipelines.ts';

/** Counts the pipelines compiling under one `maxInFlight`, also in the `compile` calls it starts. */
export interface Limit {
  readonly max: number;
  /** The limit this one lowers, whose slots its pipelines hold too */
  readonly outer: Limit | undefined;
  /** What the error of a pipeline that fails compares its bindings with */
  readonly limits: BindingsOptions['limits'];
  running: number;
  readonly waiting: (() => void)[];
}

// Set only while `withLimit` runs
let current: Limit | undefined;

/** Returns the limit of the `compile` call starting the caller, for work it starts after an await. */
export const currentLimit = () => current;

/** Calls `start` with `limit` current, so a `compile` it calls synchronously shares it. */
export function withLimit<T>(limit: Limit | undefined, start: () => T): T {
  const outer = current;
  current = limit;
  try {
    return start();
  } finally {
    current = outer;
  }
}

export function fullIn(limit: Limit | undefined): Limit | undefined {
  for (let at = limit; at; at = at.outer) if (at.running >= at.max) return at;
  return undefined;
}

export function take(limit: Limit) {
  for (let at: Limit | undefined = limit; at; at = at.outer) at.running += 1;
}

export function release(limit: Limit) {
  for (let at: Limit | undefined = limit; at; at = at.outer) {
    at.running -= 1;
    for (const wake of at.waiting.splice(0)) wake();
  }
}

/** Resolves once `full` frees a slot or the signal aborts, and stops waiting for the other. */
export function freed(full: Limit, signal: AbortSignal | undefined) {
  return new Promise<void>((resolve) => {
    const wake = () => {
      const at = full.waiting.indexOf(wake);
      if (at >= 0) full.waiting.splice(at, 1);
      signal?.removeEventListener('abort', wake);
      resolve();
    };
    full.waiting.push(wake);
    signal?.addEventListener('abort', wake);
  });
}
