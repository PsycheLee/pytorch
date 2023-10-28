from enum import Enum
from typing import Optional, Iterable, Callable, Any, Dict, List, Tuple

from .analysis.prof_common_func.constant import print_warn_msg


class ProfilerAction(Enum):
    NONE = 0
    WARMUP = 1
    RECORD = 2
    RECORD_AND_SAVE = 3


def schedule(
    *, wait: int, warmup: int, active: int, repeat: int = 0, skip_first: int = 0
) -> Callable:
    """
    Returns a callable that can be used as profiler ``schedule`` argument. The profiler will skip
    the first ``skip_first`` steps, then wait for ``wait`` steps, then do the warmup for the next ``warmup`` steps,
    then do the active recording for the next ``active`` steps and then repeat the cycle starting with ``wait`` steps.
    The optional number of cycles is specified with the ``repeat`` parameter, the zero value means that
    the cycles will continue until the profiling is finished.
    """

    def schedule_fn(step: int) -> ProfilerAction:
        if step < 0:
            raise ValueError("Invalid parameter step, which must be not less than 0.")
        if step < skip_first:
            return ProfilerAction.NONE
        else:
            step -= skip_first
        num_steps = wait + warmup + active
        if repeat > 0 and step / num_steps >= repeat:
            return ProfilerAction.NONE
        mod_step = step % num_steps
        if mod_step < wait:
            return ProfilerAction.NONE
        elif mod_step < wait + warmup:
            return ProfilerAction.WARMUP
        else:
            return (
                ProfilerAction.RECORD
                if mod_step < num_steps - 1
                else ProfilerAction.RECORD_AND_SAVE
            )

    if wait < 0:
        print_warn_msg("Invalid parameter wait, reset it to 0.")
        wait = 0
    if warmup < 0:
        print_warn_msg("Invalid parameter warmup, reset it to 0.")
        warmup = 0
    if active <= 0:
        print_warn_msg("Invalid parameter active, reset it to 1.")
        active = 1
    if repeat < 0:
        print_warn_msg("Invalid parameter repeat, reset it to 0.")
        repeat = 0
    if skip_first < 0:
        print_warn_msg("Invalid parameter skip_first, reset it to 0.")
        skip_first = 0

    if warmup == 0:
        print_warn_msg("Profiler won't be using warmup, this can skew profiler results")
    return schedule_fn


def default_schedule_fn(_: int) -> ProfilerAction:
    """
    Default profiler behavior - immediately starts recording the events,
    keeps doing it on every profiler step.
    """
    return ProfilerAction.RECORD
