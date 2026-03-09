import os
import torch
import sympy
import functools


class NPUSizeHintBuckets:
    _buckets = []
    _current_bucket_id = None
    _base_cache_dir = None
    _original_cache_dir = None
    _is_patched = False

    @classmethod
    def set_buckets(cls, buckets):
        cls._buckets = sorted(buckets) if buckets else []

    @classmethod
    def get_buckets(cls):
        return cls._buckets

    @classmethod
    def get_boundary(cls, val):
        if not cls._buckets or not isinstance(val, int):
            return "dyn"
        for b in cls._buckets:
            if val <= b:
                return b
        return cls._buckets[-1]

    @classmethod
    def get_hint(cls, real_val):
        if not cls._buckets or not isinstance(real_val, int):
            return real_val
        for b in cls._buckets:
            if real_val <= b:
                return b // 2
        return cls._buckets[-1]

    @classmethod
    def get_bucket_index(cls, real_val):
        if not cls._buckets or not isinstance(real_val, int):
            return -1
        for i, b in enumerate(cls._buckets):
            if real_val <= b:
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
        cls._original_cache_dir = None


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
    if NPUSizeHintBuckets._is_patched:
        return
    
    global _original_size_hint
    if _original_size_hint is not None:
        return
    
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    
    _original_size_hint = ShapeEnv.size_hint

    @functools.wraps(_original_size_hint)
    def npu_size_hint_proxy(self, expr, *args, **kwargs):
        real_hint = _original_size_hint(self, expr, *args, **kwargs)
        
        if isinstance(real_hint, int) and not isinstance(real_hint, bool):
            return NPUSizeHintBuckets.get_hint(real_hint)
        
        return real_hint

    ShapeEnv.size_hint = npu_size_hint_proxy
    NPUSizeHintBuckets._is_patched = True
    print("[NPU_BUCKET] ShapeEnv.size_hint has been safely patched.")


def inject_bucket_guards(example_inputs):
    print(f"[NPU_BUCKET] inject_bucket_guards called with inputs: {example_inputs}")
    
    for x in example_inputs:
        if hasattr(x, "shape"):
            for s in x.shape:
                print(f"[NPU_BUCKET] Processing dimension: {s}, type: {type(s)}")
                
                if not isinstance(s, int) and hasattr(s, "node"):
                    shape_env = s.node.shape_env
                    if shape_env is not None:
                        real_val = shape_env.size_hint(s)
                        boundary = NPUSizeHintBuckets.get_boundary(real_val)
                        
                        print(f"[NPU_BUCKET] real_val: {real_val}, boundary: {boundary}")
                        
                        if boundary != "dyn":
                            guard_expr = sympy.Le(s, boundary)
                            shape_env.evaluate_expr(guard_expr)
                            print(f"[NPU_BUCKET] Applied Guard: {s} <= {boundary}")


def unpatch_inductor_size_hints():
    global _original_size_hint
    
    if _original_size_hint is None:
        return
    
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    
    ShapeEnv.size_hint = _original_size_hint
    _original_size_hint = None
    NPUSizeHintBuckets._is_patched = False


def setup_bucket_cache_dir(bucket_id):
    print(f"[NPU_BUCKET] setup_bucket_cache_dir called with bucket_id={bucket_id}")
    
    if bucket_id is None:
        return False
    
    bucket_cache_dir = NPUSizeHintBuckets.get_bucket_cache_dir(bucket_id)
    print(f"[NPU_BUCKET] bucket_cache_dir={bucket_cache_dir}")
    
    if bucket_cache_dir is None:
        return False
    
    os.makedirs(bucket_cache_dir, exist_ok=True)
    
    import torch._inductor.config as conf
    
    if NPUSizeHintBuckets._original_cache_dir is None:
        NPUSizeHintBuckets._original_cache_dir = getattr(conf, 'cache_dir', None)
    
    targets = [
        (conf, "cache_dir"),
        (getattr(conf, 'cpp', None), "cache_dir") if hasattr(conf, 'cpp') else (None, None),
        (getattr(conf, 'triton', None), "cache_dir") if hasattr(conf, 'triton') else (None, None),
    ]
    
    for obj, attr in targets:
        if obj is not None and hasattr(obj, attr):
            setattr(obj, attr, bucket_cache_dir)
            print(f"[NPU_BUCKET] Set {obj.__name__}.{attr} = {bucket_cache_dir}")
    
    conf.fx_graph_cache = False
    print(f"[NPU_BUCKET] Set fx_graph_cache = False")
    
    return True
