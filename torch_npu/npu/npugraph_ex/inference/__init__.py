__all__ = [
    "cache_compile",
    "readable_cache",
]

from typing import Optional, Callable


def cache_compile(func, *, dynamic: bool = True, cache_dir: Optional[str] = None, global_rank: Optional[int] = None,
                  tp_rank: Optional[int] = None, pp_rank: Optional[int] = None, **kwargs) -> Callable:
    import torchair
    from torchair import CompilerConfig
    from torchair.configs.npugraph_ex_config import _process_kwargs_options

    compile_config = CompilerConfig()
    compile_config.mode = "reduce-overhead"
    _process_kwargs_options(compile_config, kwargs)
    return torchair.inference.cache_compile(func, config=compile_config, dynamic=dynamic, cache_dir=cache_dir,
                                            global_rank=global_rank, tp_rank=tp_rank, pp_rank=pp_rank, **kwargs)


def readable_cache(cache_bin, print_output=True, file=None):
    import torchair
    return torchair.inference.readable_cache(cache_bin, print_output=print_output, file=file)