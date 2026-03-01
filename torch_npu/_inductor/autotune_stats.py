import os
import csv
import logging
from datetime import datetime
import portalocker
import psutil


class AutotuneStatsManager:
    def __init__(self, enabled: bool, log: logging.Logger):
        self.enabled = enabled

        if not enabled:
            return

        self.run_ts = self._get_run_ts()
        self.logs_dir = self._create_logs_dir()

        self.csv_paths = {}
        self.schemas = {}

        self.log = log
        self._setup_logger()

        self.register_csv(
            "duration-stats",
            ["Kernel", "Stage", "Duration(ms)", "Configs",
             "Start TS", "End TS"],
            create_now=True
        )

        self.register_csv(
            "config-stats",
            ["Kernel", "Config", "CompileTime_ms",
             "BenchmarkTime_us", "Status", "ErrorReason"],
            create_now=False
        )

    def _get_run_ts(self):
        """
        Return a stable timestamp string identifying the current logical run

        Notes
        -----
        This implementation assumes the current torch.async_compile behavior.

        If in the future the first kernel is executed concurrently with other
        kernels, the run identifier should be derived from the grandparent
        process ID (i.e., write grandparent.pid as RUN_PID) to preserve a
        consistent run scope.
        """
        def write_run_info():
            ts = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
            with portalocker.Lock("/tmp/run_info", "w", timeout=2) as f:
                f.write(f"{proc.pid},{ts}\n")
            return ts

        proc = psutil.Process(os.getpid())
        grandparent = proc.parent().parent()

        try:
            with portalocker.Lock("/tmp/run_info", "r", timeout=2) as f:
                run_pid, ts = f.read().strip().split(",", 1)
        except FileNotFoundError:
            return write_run_info()

        if not grandparent or grandparent.pid != int(run_pid):
            return write_run_info()

        return ts

    def _create_logs_dir(self):
        path = os.path.join(os.getcwd(), "autotune_logs")
        os.makedirs(path, exist_ok=True)
        return path

    def _setup_logger(self):
        if not self.log.handlers:
            log_file = os.path.join(
                self.logs_dir,
                f"npu_triton_heuristics-{self.run_ts}.log",
            )

            handler = logging.FileHandler(log_file)
            handler.setFormatter(logging.Formatter(
                "%(asctime)s - %(levelname)s - %(message)s"
            ))

            self.log.addHandler(handler)
            self.log.setLevel(logging.INFO)
            print("log file:", log_file)

    def register_csv(self, name, headers, create_now=False):
        self.schemas[name] = headers

        if create_now:
            self._ensure_csv_created(name)

    def _ensure_csv_created(self, name):
        if name in self.csv_paths:
            return self.csv_paths[name]

        path = os.path.join(
            self.logs_dir,
            f"{name}-{self.run_ts}.csv"
        )

        with portalocker.Lock(path, "a+", timeout=2) as f:
            f.seek(0)
            if not f.read():
                csv.writer(f).writerow(self.schemas[name])

        self.csv_paths[name] = path
        return path

    def write(self, name, row):
        if not self.enabled:
            return

        path = self._ensure_csv_created(name)

        with open(path, "a", newline="") as f:
            csv.writer(f).writerow(row)