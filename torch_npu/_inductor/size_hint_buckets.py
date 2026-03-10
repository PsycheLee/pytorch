import os
import logging
import torch
import sympy
import functools


logger = logging.getLogger("torch_npu.size_hint_buckets")
logger.setLevel(logging.DEBUG)


class NPUSizeHintBuckets:
    """管理 NPU 的档位（Bucket）配置"""
    
    _buckets = []
    _current_bucket_id = None
    _is_patched = False
    _in_guard_injection = False

    @classmethod
    def set_buckets(cls, buckets):
        """设置档位边界"""
        cls._buckets = sorted(buckets) if buckets else []

    @classmethod
    def get_buckets(cls):
        """获取档位边界"""
        return cls._buckets

    @classmethod
    def get_boundary(cls, val):
        """获取档位边界值"""
        if not cls._buckets or not isinstance(val, int):
            return "dyn"
        for b in cls._buckets:
            if val <= b:
                return b
        return cls._buckets[-1]

    @classmethod
    def get_hint(cls, real_val):
        """获取档位对应的 hint 值"""
        if not cls._buckets or not isinstance(real_val, int):
            return real_val
        for b in cls._buckets:
            if real_val <= b:
                return b // 2
        return cls._buckets[-1]

    @classmethod
    def get_bucket_index(cls, real_val):
        """获取档位索引"""
        if not cls._buckets or not isinstance(real_val, int):
            return -1
        for i, b in enumerate(cls._buckets):
            if real_val <= b:
                return i
        return len(cls._buckets)

    @classmethod
    def compute_bucket_id(cls, shapes):
        """计算输入 shape 对应的档位 ID"""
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
        """设置当前档位 ID"""
        cls._current_bucket_id = bucket_id

    @classmethod
    def get_current_bucket_id(cls):
        """获取当前档位 ID"""
        return cls._current_bucket_id


_original_size_hint = None


def _init_buckets_from_env():
    """从环境变量初始化档位"""
    env_val = os.environ.get("TORCHINDUCTOR_SHAPING_BUCKETS", "")
    if env_val:
        try:
            buckets = [int(x.strip()) for x in env_val.split(",") if x.strip()]
            NPUSizeHintBuckets.set_buckets(buckets)
        except ValueError:
            pass


_init_buckets_from_env()


def patch_inductor_size_hints():
    """Patch ShapeEnv.size_hint 来注入档位逻辑"""
    global _original_size_hint
    
    if NPUSizeHintBuckets._is_patched:
        return
    
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    
    _original_size_hint = ShapeEnv.size_hint
    
    @functools.wraps(_original_size_hint)
    def npu_size_hint_proxy(self, expr, *args, **kwargs):
        result = _original_size_hint(self, expr, *args, **kwargs)
        
        # 防止递归调用
        if NPUSizeHintBuckets._in_guard_injection:
            return result
        
        bucket_id = NPUSizeHintBuckets.get_current_bucket_id()
        
        # 处理档位逻辑
        try:
            if hasattr(result, '__int__'):
                int_result = int(result)
                if isinstance(int_result, int) and not isinstance(int_result, bool):
                    hint = NPUSizeHintBuckets.get_hint(int_result)
                    
                    # 注入 Guard 约束
                    if bucket_id is not None:
                        try:
                            NPUSizeHintBuckets._in_guard_injection = True
                            if hasattr(expr, 'free_symbols'):
                                for sym in expr.free_symbols:
                                    if hasattr(sym, 'name') and sym.name.startswith('s'):
                                        boundary = NPUSizeHintBuckets.get_boundary(int_result)
                                        if boundary != "dyn":
                                            guard_expr = sympy.Le(sym, boundary)
                                            logger.debug(f"Injecting Guard: {sym} <= {boundary}")
                                            self.evaluate_expr(guard_expr)
                        except Exception:
                            pass
                        finally:
                            NPUSizeHintBuckets._in_guard_injection = False
                    
                    return sympy.Integer(hint)
        except Exception:
            pass
        
        return result

    ShapeEnv.size_hint = npu_size_hint_proxy
    NPUSizeHintBuckets._is_patched = True
    logger.debug("ShapeEnv.size_hint has been patched.")
