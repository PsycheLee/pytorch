import os
import torch
import sympy


class NPUSizeHintBuckets:
    _buckets = []
    _current_bucket_id = None
    _base_cache_dir = None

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
    def compute_bucket_id(cls, shapes):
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
    def set_current_bucket_id(cls, bucket_id):
        cls._current_bucket_id = bucket_id

    @classmethod
    def get_current_bucket_id(cls):
        return cls._current_bucket_id

    @classmethod
    def set_base_cache_dir(cls, cache_dir):
        cls._base_cache_dir = cache_dir

    @classmethod
    def get_base_cache_dir(cls):
        return cls._base_cache_dir

    @classmethod
    def get_bucket_cache_dir(cls, bucket_id):
        if cls._base_cache_dir is None or bucket_id is None:
            return None
        return os.path.join(cls._base_cache_dir, f"npu_bucket_{bucket_id}")

    @classmethod
    def reset(cls):
        cls._buckets = []
        cls._current_bucket_id = None
        cls._base_cache_dir = None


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
    if bucket_index < 0 or bucket_index > len(buckets):
        return None, None
    
    if bucket_index == 0:
        lower_bound = 0
    else:
        lower_bound = buckets[bucket_index - 1]
    
    if bucket_index >= len(buckets):
        upper_bound = None
    else:
        upper_bound = buckets[bucket_index]
    
    return lower_bound, upper_bound


def patch_inductor_size_hints():
    global _original_size_hint
    
    if _original_size_hint is not None:
        return
    
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    
    _original_size_hint = ShapeEnv.size_hint

    def npu_size_hint_proxy(self, expr, *args, **kwargs):
        real_hint = _original_size_hint(self, expr, *args, **kwargs)
        
        buckets = NPUSizeHintBuckets.get_buckets()
        if not buckets:
            return real_hint
        
        if not isinstance(real_hint, int) or isinstance(real_hint, bool):
            return real_hint
        
        bucketed_hint = NPUSizeHintBuckets.get_hint(real_hint)
        bucket_index = NPUSizeHintBuckets.get_bucket_index(real_hint)
        
        print(f"[NPU_BUCKET_DEBUG] size_hint_proxy: expr={expr}, real_hint={real_hint}, bucketed_hint={bucketed_hint}, bucket_index={bucket_index}")
        
        if bucket_index >= 0:
            try:
                lower_bound, upper_bound = _get_bucket_bounds(bucket_index, buckets)
                
                if upper_bound is not None:
                    guard_expr = sympy.Lt(expr, upper_bound)
                    print(f"[NPU_BUCKET_DEBUG] Adding guard: {expr} < {upper_bound}")
                    self.evaluate_expr(guard_expr)
                
                if lower_bound is not None and lower_bound > 0:
                    guard_expr = sympy.Ge(expr, lower_bound)
                    print(f"[NPU_BUCKET_DEBUG] Adding guard: {expr} >= {lower_bound}")
                    self.evaluate_expr(guard_expr)
            except Exception as e:
                print(f"[NPU_BUCKET_DEBUG] Guard injection failed: {e}")
        
        return bucketed_hint

    ShapeEnv.size_hint = npu_size_hint_proxy


def unpatch_inductor_size_hints():
    global _original_size_hint
    
    if _original_size_hint is None:
        return
    
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    
    ShapeEnv.size_hint = _original_size_hint
    _original_size_hint = None


def setup_bucket_cache_dir(bucket_id):
    print(f"[NPU_BUCKET_DEBUG] setup_bucket_cache_dir called with bucket_id={bucket_id}")
    
    if bucket_id is None:
        print(f"[NPU_BUCKET_DEBUG] bucket_id is None, returning False")
        return False
    
    bucket_cache_dir = NPUSizeHintBuckets.get_bucket_cache_dir(bucket_id)
    print(f"[NPU_BUCKET_DEBUG] bucket_cache_dir={bucket_cache_dir}")
    
    if bucket_cache_dir is None:
        print(f"[NPU_BUCKET_DEBUG] bucket_cache_dir is None, returning False")
        return False
    
    os.makedirs(bucket_cache_dir, exist_ok=True)
    print(f"[NPU_BUCKET_DEBUG] Created cache directory: {bucket_cache_dir}")
    
    import torch._inductor.config as conf
    
    targets = [
        (conf, "cache_dir"),
        (getattr(conf, 'cpp', None), "cache_dir") if hasattr(conf, 'cpp') else (None, None),
        (getattr(conf, 'triton', None), "cache_dir") if hasattr(conf, 'triton') else (None, None),
    ]
    
    for obj, attr in targets:
        if obj is not None and hasattr(obj, attr):
            setattr(obj, attr, bucket_cache_dir)
            print(f"[NPU_BUCKET_DEBUG] Set {obj.__name__}.{attr} = {bucket_cache_dir}")
    
    return True
