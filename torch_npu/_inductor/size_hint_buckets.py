import os
import torch
import sympy


class NPUSizeHintBuckets:
    _buckets = []
    _current_bucket_signature = None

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
    def get_bucket_index(cls, real_val):
        if not cls._buckets or not isinstance(real_val, int):
            return -1
        
        for i, b in enumerate(cls._buckets):
            if real_val < b:
                return i
        return len(cls._buckets)

    @classmethod
    def compute_bucket_signature(cls, shapes):
        if not cls._buckets or not shapes:
            return None
        
        bucket_indices = []
        for shape in shapes:
            if hasattr(shape, '__iter__'):
                for dim in shape:
                    if isinstance(dim, int):
                        bucket_indices.append(cls.get_bucket_index(dim))
        
        if not bucket_indices:
            return None
        
        return "_".join(str(idx) for idx in bucket_indices)

    @classmethod
    def set_current_bucket_signature(cls, signature):
        cls._current_bucket_signature = signature

    @classmethod
    def get_current_bucket_signature(cls):
        return cls._current_bucket_signature

    @classmethod
    def reset(cls):
        cls._buckets = []
        cls._current_bucket_signature = None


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


def _get_bucket_bounds(bucket_index, buckets):
    if bucket_index < 0 or bucket_index >= len(buckets):
        return None, None
    
    if bucket_index == 0:
        lower_bound = 0
    else:
        lower_bound = buckets[bucket_index - 1]
    
    upper_bound = buckets[bucket_index]
    
    return lower_bound, upper_bound


def patch_inductor_size_hints():
    global _original_size_hint
    
    if _original_size_hint is not None:
        return
    
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    
    _original_size_hint = ShapeEnv.size_hint

    def npu_size_hint_proxy(self, expr, allow_none=False):
        real_hint = _original_size_hint(self, expr, allow_none=allow_none)
        
        buckets = NPUSizeHintBuckets.get_buckets()
        if not buckets:
            return real_hint
        
        if not isinstance(real_hint, int) or isinstance(real_hint, bool):
            return real_hint
        
        bucketed_hint = NPUSizeHintBuckets.get_hint(real_hint)
        bucket_index = NPUSizeHintBuckets.get_bucket_index(real_hint)
        
        if bucket_index >= 0 and hasattr(expr, 'node'):
            try:
                lower_bound, upper_bound = _get_bucket_bounds(bucket_index, buckets)
                if lower_bound is not None and upper_bound is not None:
                    if bucket_index == 0:
                        guard_expr = sympy.Lt(expr, upper_bound)
                    else:
                        guard_expr = sympy.And(
                            sympy.Ge(expr, lower_bound),
                            sympy.Lt(expr, upper_bound)
                        )
                    
                    self.evaluate_guards_for_expression(guard_expr, sympy.And)
            except Exception:
                pass
        
        return bucketed_hint

    ShapeEnv.size_hint = npu_size_hint_proxy


def unpatch_inductor_size_hints():
    global _original_size_hint
    
    if _original_size_hint is None:
        return
    
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    
    ShapeEnv.size_hint = _original_size_hint
    _original_size_hint = None
