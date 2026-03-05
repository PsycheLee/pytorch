#!/usr/bin/env python3
"""
Test script for shaping_buckets size_hint normalization mechanism.

Usage:
    python test_size_hint_bucket.py

Environment variable mode:
    TORCHINDUCTOR_SHAPING_BUCKETS="128,512,1024" python test_size_hint_bucket.py

API mode (via torch.compile options):
    See test_api_mode() function
"""
import sys
sys.path.insert(0, '.')


def test_core_logic():
    """Test the core normalization logic"""
    from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets
    
    buckets = [128, 512, 1024]
    NPUSizeHintBuckets.set_buckets(buckets)
    
    test_cases = [
        (32, 64),
        (64, 64),
        (127, 64),
        (128, 256),
        (200, 256),
        (500, 256),
        (511, 256),
        (512, 512),
        (700, 512),
        (1000, 512),
        (1023, 512),
        (1024, 1024),
        (2000, 1024),
        (10000, 1024),
    ]
    
    print("="*60)
    print("Testing NPUSizeHintBuckets.get_hint():")
    print(f"  Buckets: {buckets}")
    print(f"  Mapping strategy:")
    print(f"    - size_hint < 128          -> 64  (128/2)")
    print(f"    - 128 <= size_hint < 512   -> 256 (512/2)")
    print(f"    - 512 <= size_hint < 1024  -> 512 (1024/2)")
    print(f"    - size_hint >= 1024        -> 1024")
    print()
    
    all_passed = True
    for input_val, expected in test_cases:
        result = NPUSizeHintBuckets.get_hint(input_val)
        status = "PASS" if result == expected else "FAIL"
        if result != expected:
            all_passed = False
        print(f"  Input: {input_val:5d} -> Expected: {expected:5d}, Got: {result:5d} [{status}]")
    
    print("\nTesting empty buckets (passthrough):")
    NPUSizeHintBuckets.set_buckets([])
    result = NPUSizeHintBuckets.get_hint(100)
    status = "PASS" if result == 100 else "FAIL"
    print(f"  Input: 100, Empty buckets -> Got: {result} [{status}]")
    if result != 100:
        all_passed = False
    
    NPUSizeHintBuckets.set_buckets(buckets)
    return all_passed


def test_patch_mechanism():
    """Test the Monkey Patch mechanism"""
    print("\n" + "="*60)
    print("Testing Monkey Patch mechanism:")
    
    try:
        from torch_npu._inductor.size_hint_buckets import (
            NPUSizeHintBuckets, 
            patch_inductor_size_hints, 
            unpatch_inductor_size_hints
        )
        
        NPUSizeHintBuckets.set_buckets([128, 512, 1024])
        
        print("  Applying patch...")
        patch_inductor_size_hints()
        
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        
        print("  Verifying ShapeEnv.size_hint is patched...")
        has_proxy = "npu_size_hint_proxy" in str(ShapeEnv.size_hint)
        status = "PASS" if has_proxy else "FAIL"
        print(f"  ShapeEnv.size_hint contains 'npu_size_hint_proxy': {has_proxy} [{status}]")
        
        print("  Removing patch...")
        unpatch_inductor_size_hints()
        
        has_proxy_after = "npu_size_hint_proxy" in str(ShapeEnv.size_hint)
        status = "PASS" if not has_proxy_after else "FAIL"
        print(f"  ShapeEnv.size_hint restored: {not has_proxy_after} [{status}]")
        
        return has_proxy and not has_proxy_after
    except Exception as e:
        print(f"  Error: {e}")
        return False


def test_cache_key_scenario():
    """Test that same bucket produces same size_hint for cache key"""
    print("\n" + "="*60)
    print("Testing cache key scenario:")
    
    from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets
    
    buckets = [128, 512, 1024]
    NPUSizeHintBuckets.set_buckets(buckets)
    
    shape1 = [100, 200, 300]
    shape2 = [50, 150, 400]
    shape3 = [127, 511, 1023]
    
    hints1 = [NPUSizeHintBuckets.get_hint(s) for s in shape1]
    hints2 = [NPUSizeHintBuckets.get_hint(s) for s in shape2]
    hints3 = [NPUSizeHintBuckets.get_hint(s) for s in shape3]
    
    print(f"  Shape1: {shape1} -> hints: {hints1}")
    print(f"  Shape2: {shape2} -> hints: {hints2}")
    print(f"  Shape3: {shape3} -> hints: {hints3}")
    
    all_same = (hints1 == hints2 == hints3)
    status = "PASS" if all_same else "FAIL"
    print(f"  All produce same hints: {all_same} [{status}]")
    print(f"  -> Same cache key will be generated for kernel reuse!")
    
    return all_same


def test_env_initialization():
    """Test environment variable initialization"""
    print("\n" + "="*60)
    print("Testing environment variable initialization:")
    
    import os
    original_env = os.environ.get("TORCHINDUCTOR_SHAPING_BUCKETS", "")
    
    os.environ["TORCHINDUCTOR_SHAPING_BUCKETS"] = "256,1024,4096"
    
    import importlib
    import torch_npu._inductor.size_hint_buckets as bucket_module
    importlib.reload(bucket_module)
    
    buckets = bucket_module.NPUSizeHintBuckets.get_buckets()
    expected = [256, 1024, 4096]
    status = "PASS" if buckets == expected else "FAIL"
    print(f"  ENV='256,1024,4096' -> buckets: {buckets} [{status}]")
    
    if original_env:
        os.environ["TORCHINDUCTOR_SHAPING_BUCKETS"] = original_env
    else:
        os.environ.pop("TORCHINDUCTOR_SHAPING_BUCKETS", None)
    
    importlib.reload(bucket_module)
    
    return buckets == expected


def main():
    print("\n" + "="*60)
    print("Size Hint Bucket Normalization Test Suite")
    print("="*60)
    
    results = []
    
    results.append(("Core Logic", test_core_logic()))
    results.append(("Patch Mechanism", test_patch_mechanism()))
    results.append(("Cache Key Scenario", test_cache_key_scenario()))
    results.append(("ENV Initialization", test_env_initialization()))
    
    print("\n" + "="*60)
    print("Test Summary:")
    print("="*60)
    
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "="*60)
    if all_passed:
        print("All tests PASSED!")
        return 0
    else:
        print("Some tests FAILED!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
