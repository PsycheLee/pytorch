import os


def _load_mocker():
    import ctypes
    package_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mocker_path = str(os.path.join(package_path, "lib", "libnpu_mocker.so"))
    mocker = ctypes.CDLL(mocker_path, ctypes.RTLD_GLOBAL)
    mocker.SetCostOfCompileAndExecute(0, 0, 0)
    mocker.SetCostOfAsyncMemcpy(0, 0, 0)
    mocker.SetCostOfRecordEvent(0, 0, 0)
    mocker.SetCostOfWaitEvent(0, 0, 0)
    mocker.SetCostOfLazyDestroyEvent(0, 0, 0)
    mocker.SetCostOfResetEvent(0, 0, 0)


def _mock_pg():
    import inspect
    import torch.distributed as dist
    _origin = dist.init_process_group

    def _mock_init_process_group(*args, **kwargs):
        kwargs = inspect.signature(_origin).bind(*args, **kwargs)
        kwargs.apply_defaults()
        kwargs = dict(kwargs.arguments)
        kwargs.pop("init_method")

        store = dist.FileStore("dummy_pg.store", kwargs["world_size"])
        store.set("0//npu//0", "x" * 4108)
        store.set("0//npu//version_key", "git@HEAD")
        kwargs["store"] = store

        print(f"{'*' * 5} You are running in fake mode and pg will init locally with dummy store {'*' * 5}", flush=True)
        assert kwargs["rank"] >= 0, f"Expect rank {kwargs['rank']} >=0 in single process pg mode"
        assert kwargs["world_size"] > 0, f"Expect world_size {kwargs['world_size']} > 0 in single process pg mode"

        return _origin(**kwargs)

    dist.init_process_group = _mock_init_process_group


if os.getenv("TORCH_NPU_FAKE_MODE", None) == "1":
    _load_mocker()
    if os.getenv("TORCH_NPU_FAKE_MODE_SINGLE_PROCESS_PG", None) == "1":
        _mock_pg()
