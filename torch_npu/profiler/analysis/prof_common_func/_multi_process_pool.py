import atexit
import os
import signal
from concurrent import futures

from ._singleton import Singleton


@Singleton
class MultiProcessPool:
    def __init__(self):
        self._pool = None
        self._processes = set()
        atexit.register(self.close_pool)

    def init_pool(self, max_workers=4):
        if not self._pool:
            self._pool = futures.ProcessPoolExecutor(max_workers=max_workers)
            # 捕获进程创建事件以跟踪PID
            self._pool._mp_context.Process = self._track_process
        return self._pool

    def _track_process(self, *args, **kwargs):
        process = futures.ProcessPoolExecutor._mp_context.Process(*args, **kwargs)
        self._processes.add(process)
        return process

    def close_pool(self, wait: bool = True):
        if self._pool:
            self._pool.shutdown(wait=wait)
            self._pool = None
        # 强制终止所有未退出的子进程
        for process in self._processes:
            if process.is_alive():
                try:
                    os.kill(process.pid, signal.SIGTERM)
                    # 等待进程终止
                    process.join(timeout=5)
                    # 如果仍未终止则强制杀死
                    if process.is_alive():
                        os.kill(process.pid, signal.SIGKILL)
                except (OSError):
                    pass
        self._processes.clear()

    def submit_task(self, func, *args, **kwargs):
        if not self._pool:
            return
        self._pool.submit(func, *args, **kwargs)
