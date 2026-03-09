import os
import torch
import sympy
import functools
import traceback


class NPUSizeHintBuckets:
    _buckets = []
    _current_bucket_id = None
    _base_cache_dir = None
    _original_cache_dir = None
    _is_patched = False
    _current_inputs = None
    _dynamo_patched = False
    _in_guard_injection = False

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
    def set_current_inputs(cls, inputs):
        cls._current_inputs = inputs
    
    @classmethod
    def get_current_inputs(cls):
        return cls._current_inputs
    
    @classmethod
    def set_current_bucket(cls, bucket_id, inputs, cache_dir):
        cls._current_bucket_id = bucket_id
        cls._current_inputs = inputs
        cls._base_cache_dir = cache_dir
        print(f"[NPU_BUCKET] Set current bucket: {bucket_id}, cache_dir: {cache_dir}")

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
        cls._current_inputs = None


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


def patch_dynamo_compile():
    """Patch Dynamo 的编译函数，在每次编译时注入 bucket guard"""
    
    if NPUSizeHintBuckets._dynamo_patched:
        return
    
    try:
        import torch._dynamo.convert_frame as convert_frame
        
        if not hasattr(convert_frame.ConvertFrameAssert, '_call_orig'):
            convert_frame.ConvertFrameAssert._call_orig = convert_frame.ConvertFrameAssert.__call__
            
            @functools.wraps(convert_frame.ConvertFrameAssert._call_orig)
            def patched_call(self, frame, cache_entry, hooks, frame_state, *, skip=0):
                buckets = NPUSizeHintBuckets.get_buckets()
                
                print(f"[NPU_BUCKET] ConvertFrameAssert.__call__ called: buckets={bool(buckets)}, cache_entry={cache_entry is not None}")
                
                bucket_id = NPUSizeHintBuckets.get_current_bucket_id()
                
                if buckets and bucket_id is not None:
                    try:
                        import torch._inductor.config as conf
                        conf.fx_graph_cache = False
                        print(f"[NPU_BUCKET] Disabled fx_graph_cache for bucket: {bucket_id}")
                    except Exception as e:
                        print(f"[NPU_BUCKET] Error disabling fx_graph_cache: {e}")
                
                return convert_frame.ConvertFrameAssert._call_orig(self, frame, cache_entry, hooks, frame_state, skip=skip)
            
            convert_frame.ConvertFrameAssert.__call__ = patched_call
            NPUSizeHintBuckets._dynamo_patched = True
            print("[NPU_BUCKET] Patched Dynamo ConvertFrameAssert.__call__")
    except Exception as e:
        import traceback
        print(f"[NPU_BUCKET] Failed to patch Dynamo: {e}")
        traceback.print_exc()


def patch_inductor_size_hints():
    global _original_size_hint
    
    if NPUSizeHintBuckets._is_patched:
        patch_dynamo_compile()
        return
    
    global _original_size_hint
    if _original_size_hint is not None:
        patch_dynamo_compile()
        return
    
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    
    _original_size_hint = ShapeEnv.size_hint
    
    @functools.wraps(_original_size_hint)
    def npu_size_hint_proxy(self, expr, *args, **kwargs):
        result = _original_size_hint(self, expr, *args, **kwargs)
        
        print(f"[NPU_BUCKET] size_hint called: expr={expr}, result={result}, type={type(result)}")
        
        bucket_id = NPUSizeHintBuckets.get_current_bucket_id()
        
        if NPUSizeHintBuckets._in_guard_injection:
            return result
        
        try:
            if hasattr(result, '__int__'):
                int_result = int(result)
                if isinstance(int_result, int) and not isinstance(int_result, bool):
                    hint = NPUSizeHintBuckets.get_hint(int_result)
                    print(f"[NPU_BUCKET] size_hint: {int_result} -> {hint}, bucket_id={bucket_id}")
                    
                    if bucket_id is not None:
                        try:
                            NPUSizeHintBuckets._in_guard_injection = True
                            if hasattr(expr, 'free_symbols'):
                                for sym in expr.free_symbols:
                                    if hasattr(sym, 'name') and sym.name.startswith('s'):
                                        boundary = NPUSizeHintBuckets.get_boundary(int_result)
                                        if boundary != "dyn":
                                            guard_expr = sympy.Le(sym, boundary)
                                            print(f"[NPU_BUCKET] Injecting Guard: {sym} <= {boundary}")
                                            self.evaluate_expr(guard_expr)
                        except Exception as e:
                            print(f"[NPU_BUCKET] Guard injection error: {e}")
                        finally:
                            NPUSizeHintBuckets._in_guard_injection = False
                    
                    return sympy.Integer(hint)
        except Exception as e:
            print(f"[NPU_BUCKET] size_hint error: {e}")
        
        return result

    ShapeEnv.size_hint = npu_size_hint_proxy
    
    patch_dynamo_compile()
    
    NPUSizeHintBuckets._is_patched = True
    print("[NPU_BUCKET] ShapeEnv.size_hint has been patched.")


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
