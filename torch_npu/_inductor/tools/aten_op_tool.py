"""this tool is to compare the difference of lowerings.fallbacks between Pytorch native and torch_npu.
It is helpful to set FALLBACK_LIST in lowering_fallback_list.py.
"""

from typing import Set

from torch._inductor import lowering
from torch._ops import OpOverload, OpOverloadPacket
from torch._inductor import decomposition


def write_to_file(items: Set[str], file_name: str):
    with open(file_name, "w") as f:
        for item in items:
            f.write(f"{item},\n")
            
            
def get_base_packet(op):
    if isinstance(op, OpOverload):
        return op.overloadpacket
    return op


def get_overload_set(inputs, output_set):
    for fn in inputs:
        if isinstance(fn, OpOverloadPacket):
            for overload in fn.overloads():
                other_fn = getattr(fn, overload)
                output_set.add(other_fn)
        else:
            output_set.add(fn)
            

def process_fallback_diff() -> None:
    print(f"len(lowering.fallbacks): {len(lowering.fallbacks)}")
    
    # for torch native
    native_fallback_unique_packets = {get_base_packet(op) for op in lowering.fallbacks}
    native_fallback_unique_packets = {str(op) for op in native_fallback_unique_packets}
    write_to_file(sorted(native_fallback_unique_packets), "native_fallback_unique_packets.txt")
    print(f"torch native, len(lowering.fallbacks): {len(lowering.fallbacks)}")
    print(f"len(native_fallback_unique_packets): {len(native_fallback_unique_packets)}")
    
    # for torch npu
    from torch_npu import _inductor
    npu_fallback_unique_packets = {get_base_packet(op) for op in lowering.fallbacks}
    npu_fallback_unique_packets = {str(op) for op in npu_fallback_unique_packets}
    write_to_file(sorted(npu_fallback_unique_packets), "npu_fallback_unique_packets.txt")
    print(f"torch_npu, len(lowering.fallbacks): {len(lowering.fallbacks)}")
    print(f"len(npu_fallback_unique_packets): {len(npu_fallback_unique_packets)}")

    # diff
    npu_fallback_diff = npu_fallback_unique_packets - native_fallback_unique_packets
    write_to_file(sorted(npu_fallback_diff), "npu_fallback_diff.txt")
    print(f"len(npu_fallback_diff): {len(npu_fallback_diff)}")


def process_decomposition() -> None:
    print(f"len(decomposition.decompositions): {len(decomposition.decompositions)}")
    
    # unique decompositions
    unique_decompositions = {get_base_packet(op) for op in decomposition.decompositions}
    unique_decompositions = {str(op) for op in unique_decompositions}
    write_to_file(sorted(unique_decompositions), "unique_decompositions.txt")
    print(f"len(unique_decompositions): {len(unique_decompositions)}")
    
    
if __name__ == "__main__":
    process_decomposition()
    print('-' * 50)
    process_fallback_diff()
