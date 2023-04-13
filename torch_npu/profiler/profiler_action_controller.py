import os
import socket
import time
from enum import Enum

class ProfilerAction(Enum):
    NO_ACTIVE = 0
    WARM = 1
    ACTIVE = 2

class NpuProfCreator:
    DEFAULT_PROF_SUFFIX = "./profiler_pt"
    def __init__(self: any, worker_name: any = None, dir_name: str = "./") -> None:
        self._worker_name = worker_name
        self._dir_name = dir_name

    def create_prof_dir(self: any) -> str:
        if not self._worker_name:
            self._worker_name = "{}_{}_pt".format(socket.gethostname(), str(os.getpid()))
        worker_span_name = "{}_{}".format(self._worker_name, int(time.time() * 1000))

        total_path = os.path.join(self._dir_name, worker_span_name)
        self.make_dir(self._dir_name)
        self.make_dir(total_path)
        return total_path
    
    def create_default_prof_dir(self: any) -> str:
        target_path = self.DEFAULT_PROF_SUFFIX + "_" + str(time.time() * 1000)
        self.make_dir(target_path)
        return target_path
    
    def make_dir(self: any, target_path: str) -> any:
        if not os.path.isdir(target_path):
            try:
                os.makedirs(target_path, exist_ok=True)
            except Exception:
                raise RuntimeError("Can't create directory: " + target_path)
            
    def __call__(self: any, instance: any) -> None:
        print("Start analyze profiling data")


class ActionController:
    def __init__(self: any, msprofiler_interface: any, schedule: any, instance: any, on_trace_ready: any) -> None:
        self._msprofiler_interface = msprofiler_interface
        self._current_action = ProfilerAction.NO_ACTIVE
        self._schedule = schedule
        self._action_map = self._init_action_map()
        self._prev_action = ProfilerAction.NO_ACTIVE
        self._instance = instance
        self._on_trace_ready = on_trace_ready
        self.next_step = 0

    def _init_action_map(self: any) -> dict:
        return {
            (ProfilerAction.NO_ACTIVE, ProfilerAction.WARM): [self._init],
            (ProfilerAction.NO_ACTIVE, ProfilerAction.ACTIVE): [self._init, self._start_prof],
            (ProfilerAction.WARM, ProfilerAction.NO_ACTIVE): [self._finalize],
            (ProfilerAction.WARM, ProfilerAction.ACTIVE): [self._start_prof],
            (ProfilerAction.ACTIVE, ProfilerAction.NO_ACTIVE): [self._stop_prof, self._finalize, self._trace_ready],
            (ProfilerAction.ACTIVE, ProfilerAction.WARM): [self._stop_prof, self._finalize, self._trace_ready, self._init]
        }
    
    def transit_action(self):
        self._prev_action = self._current_action
        self._current_action = self._schedule(self.next_step)

        action_list = self._action_map.get((self._prev_action, self._current_action), [])
        if action_list:
            for action in action_list:
                action()
        
        self.next_step += 1

    def _init(self: any) -> None:
        if isinstance(self._on_trace_ready, NpuProfCreator):
            path = self._on_trace_ready.create_prof_dir()
        else:
            path = NpuProfCreator().create_default_prof_dir()
        self._msprofiler_interface.set_config(path)
        self._msprofiler_interface.init_profiler()

    def _start_prof(self: any) -> None:
        self._msprofiler_interface.start_profiler()
    
    def _stop_prof(self: any) -> None:
        self._msprofiler_interface.stop_profiler()

    def _finalize(self: any) -> None:
        self._msprofiler_interface.finalize_profiler()

    def _trace_ready(self: any) -> None:
        if self._on_trace_ready:
            self._on_trace_ready(self._instance)




