import torch
import sympy
import functools
from torch.fx.experimental.symbolic_shapes import ShapeEnv


class GuardModifier:
    """修改 Guard 逻辑的工具类"""
    
    _original_evaluate_expr = None
    _original_maybe_guard_rel = None
    _original_size_hint = None
    
    @classmethod
    def patch_evaluate_expr(cls, modifier_func=None):
        """
        Patch evaluate_expr 来拦截 guard 表达式评估
        
        Args:
            modifier_func: 一个可选的函数，用于修改 guard 表达式
                          签名: (ShapeEnv, expr) -> expr
        """
        if cls._original_evaluate_expr is not None:
            return  # 已经 patch 过了
            
        cls._original_evaluate_expr = ShapeEnv.evaluate_expr
        
        @functools.wraps(cls._original_evaluate_expr)
        def patched_evaluate_expr(self, orig_expr, *args, **kwargs):
            # 调用原始方法
            result = cls._original_evaluate_expr(self, orig_expr, *args, **kwargs)
            
            # 如果提供了 modifier_func，可以在这里修改表达式
            if modifier_func is not None:
                modified_expr = modifier_func(self, orig_expr)
                if modified_expr is not None and modified_expr != orig_expr:
                    # 重新评估修改后的表达式
                    result = cls._original_evaluate_expr(self, modified_expr, *args, **kwargs)
            
            return result
        
        ShapeEnv.evaluate_expr = patched_evaluate_expr
        print("[GuardModifier] Patched ShapeEnv.evaluate_expr")
    
    @classmethod
    def patch_maybe_guard_rel(cls, modifier_func=None):
        """
        Patch _maybe_guard_rel 来在添加 guard 之前修改表达式
        
        这个方法在 guard 被添加到 ShapeEnv 之前被调用，
        是修改 guard 表达式的最佳位置。
        
        Args:
            modifier_func: 一个可选的函数，用于修改 guard 表达式
                          签名: (ShapeEnv, expr) -> expr
        """
        if cls._original_maybe_guard_rel is not None:
            return
            
        cls._original_maybe_guard_rel = ShapeEnv._maybe_guard_rel
        
        @functools.wraps(cls._original_maybe_guard_rel)
        def patched_maybe_guard_rel(self, expr):
            # 如果提供了 modifier_func，可以在这里修改表达式
            if modifier_func is not None:
                modified_expr = modifier_func(self, expr)
                if modified_expr is not None:
                    expr = modified_expr
            
            return cls._original_maybe_guard_rel(self, expr)
        
        ShapeEnv._maybe_guard_rel = patched_maybe_guard_rel
        print("[GuardModifier] Patched ShapeEnv._maybe_guard_rel")
    
    @classmethod
    def patch_size_hint(cls, modifier_func=None):
        """
        Patch size_hint 来修改 hint 值
        
        Args:
            modifier_func: 一个可选的函数，用于修改 hint 值
                          签名: (ShapeEnv, expr, hint) -> hint
        """
        if cls._original_size_hint is not None:
            return
            
        cls._original_size_hint = ShapeEnv.size_hint
        
        @functools.wraps(cls._original_size_hint)
        def patched_size_hint(self, expr, *args, **kwargs):
            result = cls._original_size_hint(self, expr, *args, **kwargs)
            
            # 如果提供了 modifier_func，可以在这里修改 hint 值
            if modifier_func is not None:
                modified_hint = modifier_func(self, expr, result)
                if modified_hint is not None:
                    result = modified_hint
            
            return result
        
        ShapeEnv.size_hint = patched_size_hint
        print("[GuardModifier] Patched ShapeEnv.size_hint")
    
    @classmethod
    def unpatch_all(cls):
        """撤销所有 patch"""
        if cls._original_evaluate_expr is not None:
            ShapeEnv.evaluate_expr = cls._original_evaluate_expr
            cls._original_evaluate_expr = None
            print("[GuardModifier] Unpatched ShapeEnv.evaluate_expr")
        
        if cls._original_maybe_guard_rel is not None:
            ShapeEnv._maybe_guard_rel = cls._original_maybe_guard_rel
            cls._original_maybe_guard_rel = None
            print("[GuardModifier] Unpatched ShapeEnv._maybe_guard_rel")
        
        if cls._original_size_hint is not None:
            ShapeEnv.size_hint = cls._original_size_hint
            cls._original_size_hint = None
            print("[GuardModifier] Unpatched ShapeEnv.size_hint")


# 示例：添加自定义 bucket guard
def add_bucket_guard(shape_env, expr):
    """
    在 guard 被添加之前，注入 bucket 边界约束
    """
    import sympy
    
    # 检查是否是符号表达式
    if not isinstance(expr, sympy.Rel):
        return expr
    
    # 检查表达式中是否包含我们关心的符号
    # 这里可以添加自定义逻辑来决定是否修改表达式
    print(f"[GuardModifier] Processing guard: {expr}")
    
    # 返回原始表达式，不修改
    return expr


# 使用示例
if __name__ == "__main__":
    # 方式 1: Patch evaluate_expr
    GuardModifier.patch_evaluate_expr()
    
    # 方式 2: Patch _maybe_guard_rel
    # GuardModifier.patch_maybe_guard_rel(add_bucket_guard)
    
    # 方式 3: Patch size_hint
    # GuardModifier.patch_size_hint()
    
    # 测试
    x = torch.randn(4, 8)
    y = torch.randn(4, 8)
    z = x @ y.T
    
    # 撤销 patch
    GuardModifier.unpatch_all()
