import type { TgpuCommandEncoder } from 'typegpu';
import type { Frame, Outcome } from './frames.ts';

/**
 * Calls `callback` once the commands recorded so far into `target` submit or are discarded: at the
 * frame's next `submit()`, so a frame that throws after an early submit still settles what it sent.
 * A custom frame without `onSettle` reports only that it finished, and an encoder alone counts as
 * submitted at once. Private to the kit: the package entry does not export this file.
 *
 * @param callback created once, outside the frame, so recording allocates nothing. Its outcome
 * defaults to `'submitted'`, since a custom frame calls it through `afterSubmit`
 */
export function onSettle(
  target: Frame | TgpuCommandEncoder,
  callback: (outcome?: Outcome) => void,
): void {
  if (!('encoder' in target)) callback();
  else if (target.onSettle) target.onSettle(callback);
  else target.afterSubmit(callback);
}
