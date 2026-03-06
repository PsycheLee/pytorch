import os
import torch


class NPUSizeHintBuckets:
    _buckets = []

    @classmethod
    def set_buckets(cls, buckets):
        if buckets:
            cls._buckets = sorted(buckets)
        else:
            cls._buckets = []

    @classmethod
    def get_buckets(cls):
        return cls._buckets

    @classmethod
    def get_hint(cls, real_val):
        if not cls._buckets or not isinstance(real_val, int):
            return real_val
        
        for b in cls._buckets:
            if real_val < b:
                return b // 2
        return cls._buckets[-1]

    @classmethod
    def reset(cls):
        cls._buckets = []


_original_size_hint = None


def _init_buckets_from_env():
    env_val = os.environ.get("TORCHINDUCTOR_SHAPING_BUCKETS", "")
    if env_val:
        try:
            buckets = [int(x.strip()) for x in env_val.split(",") if x.strip()]
            NPUSizeHintBuckets.set_buckets(buckets)
        except ValueError:
            pass


_init_buckets_from_env()


def patch_inductor_size_hints():
    global _original_size_hint
    
    if _original_size_hint is not None:
        return
    
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    
    _original_size_hint = ShapeEnv.size_hint

    def npu_size_hint_proxy(self, expr, allow_none=False):
        real_hint = _original_size_hint(self, expr, allow_none=allow_none)
        return NPUSizeHintBuckets.get_hint(real_hint)

    ShapeEnv.size_hint = npu_size_hint_proxy


def unpatch_inductor_size_hints():
    global _original_size_hint
    
    if _original_size_hint is None:
        return
    
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    
    ShapeEnv.size_hint = _original_size_hint
    _original_size_hint = None
