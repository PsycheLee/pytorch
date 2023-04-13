from .profiler_action_controller import ProfilerAction

CLOSE_STEP = -1

class Schedule:
    def __init__(self: any, wait: int, warmup: int, active: int, repeat: int = 0, skip_first: int = 0) -> any:
        self._wait = wait
        self._warmup = warmup
        self._active = active
        self._repeat = repeat
        self._skip_first = skip_first

    def __call__(self: any, step: int) -> ProfilerAction:
        if step < self._skip_first:
            return ProfilerAction.NO_ACTIVE
        else:
            step -= self._skip_first
        num_steps = self._wait + self._warmup + self._active
        if self._repeat > 0 and step / num_steps >= self._repeat:
            return ProfilerAction.NO_ACTIVE
        mod_step = step % num_steps
        if mod_step < self._wait:
            return ProfilerAction.NO_ACTIVE
        elif mod_step < self._wait + self._warmup:
            return ProfilerAction.WARM
        else:
            return ProfilerAction.ACTIVE

def default_schedule_fn(step: int) -> ProfilerAction:
    if step == CLOSE_STEP:
        return ProfilerAction.NO_ACTIVE
    return ProfilerAction.ACTIVE
