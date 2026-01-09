from typing import Dict, List, Set, Tuple

from torch._inductor import lowering
from torch.utils._ordered_set import OrderedSet

class AtenOpManager():
    def _get_fallback_lists(self) -> Tuple[OrderedSet[str], OrderedSet[str]]:
        print(f"len(lowering.fallbacks): {len(lowering.fallbacks)}")
        
        fallback_ops = OrderedSet[str]()
        for item in lowering.fallbacks:
            fallback_ops.add(str(item))
        print(f"fallback_ops: {len(fallback_ops)}")

        dedup_fallback_set = OrderedSet[str]()
        for op_name in fallback_ops:
            if op_name.count('.') >= 2:
                items = op_name.split(".")
                dedup_fallback_set.add(".".join(items[0:2]))
            else:
                dedup_fallback_set.add(op_name)
        print(f"len(dedup_fallback_set): {len(dedup_fallback_set)}")    

        return (fallback_ops, dedup_fallback_set)
        
    def get_native_fallback_lists(self) -> Tuple[OrderedSet[str], OrderedSet[str]]:
        print("native fallbacks: -------------------")
        return self._get_fallback_lists()
    
    def get_npu_native_fallback_lists(self) -> Tuple[OrderedSet[str], OrderedSet[str]]:
        from torch_npu import _inductor
        print("npu fallbacks: -------------------")
        return self._get_fallback_lists()
    

def get_extra_fallbacks() -> Tuple[OrderedSet[str], OrderedSet[str]]:
    mgr = AtenOpManager()
    native_fallbacks, native_dedups = mgr.get_native_fallback_lists()
    npu_fallbacks, npu_dedups = mgr.get_npu_native_fallback_lists()
    print("npu extra fallbacks: ----------------")
    return (npu_fallbacks - native_fallbacks, npu_dedups - native_dedups)

def write_to_file(items: OrderedSet[str], file_name: str):
    with open(file_name, "w") as f:
        for item in items:
            f.write(f"{item}\n")
    
if __name__ == "__main__":
    extra_fallbacks, extra_fallback_dedups = get_extra_fallbacks()
    
    print(f"len(extra_fallbacks): {len(extra_fallbacks)}")
    write_to_file(extra_fallbacks, f"extra_fallbacks_{len(extra_fallbacks)}.txt")
    
    print(f"len(extra_fallback_dedups): {len(extra_fallback_dedups)}")
    write_to_file(extra_fallback_dedups, f"extra_fallback_dedups_{len(extra_fallback_dedups)}.txt")