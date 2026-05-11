import sympy
from sympy import Expr
<<<<<<< HEAD
from torch._inductor.utils import sympy_subs
=======
from torch._inductor import sizevars
>>>>>>> origin/v2.7.1


def simplify(self, expr: Expr):
    if isinstance(expr, (tuple, list)):
        return [sympy.expand(s).xreplace(self.replacements) for s in expr]
    return sympy.expand(expr).xreplace(self.replacements)
<<<<<<< HEAD
=======

def patch_simplify():
    sizevars.SizeVarAllocator.simplify = simplify
>>>>>>> origin/v2.7.1
