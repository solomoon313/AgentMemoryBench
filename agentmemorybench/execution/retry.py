"""Per-stage retries and cooperative batch pause."""

import time

from .. import siliconflow


class StreamPaused(Exception):
    """Another stream requested a batch stop at the next safe boundary."""


def run_stage(
    label,
    operation,
    *args,
    position,
    total_events,
    progress,
    retries,
    global_pause,
    finish_current=False,
    **kwargs,
):
    if progress:
        progress(position, total_events, label)
    for attempt in range(retries + 1):
        if global_pause is not None and global_pause.is_set() and (attempt or not finish_current):
            raise StreamPaused
        try:
            return operation(*args, **kwargs)
        except (siliconflow.AccountPaused, ValueError, TypeError, KeyError, FileNotFoundError):
            if global_pause is not None:
                global_pause.set()
            raise
        except Exception as exc:
            if global_pause is not None and global_pause.is_set():
                raise StreamPaused from exc
            if attempt == retries:
                if global_pause is not None:
                    global_pause.set()
                raise
            delay = min(2**attempt, 30)
            message = f"{label} retry {attempt + 1}/{retries}"
            detail = str(exc).splitlines()[0] if str(exc) else ""
            detail = siliconflow.redact(detail)
            print(
                f"Event {position + 1} {message} in {delay}s ({type(exc).__name__}): {detail[:250]}",
                flush=True,
            )
            if progress:
                progress(position, total_events, message)
            if global_pause is None:
                time.sleep(delay)
            elif global_pause.wait(delay):
                raise StreamPaused from exc
