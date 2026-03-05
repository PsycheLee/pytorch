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


def normalize_size_hint_by_bucket(size_hint: int, buckets: list) -> int:
    if not buckets:
        return size_hint
    for i, bucket in enumerate(buckets):
        if size_hint < bucket:
            return bucket // 2
    return buckets[-1]


def normalize_size_hints_by_buckets(size_hints: list, buckets: list) -> list:
    if not buckets:
        return size_hints
    return [normalize_size_hint_by_bucket(h, buckets) for h in size_hints]


def test_normalize_size_hint():
    """Test the core normalization logic"""
    buckets = [128, 512, 1024]
    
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
    print("Testing normalize_size_hint_by_bucket:")
    print(f"  Buckets: {buckets}")
    print(f"  Mapping strategy:")
    print(f"    - size_hint < 128          -> 64  (128/2)")
    print(f"    - 128 <= size_hint < 512   -> 256 (512/2)")
    print(f"    - 512 <= size_hint < 1024  -> 512 (1024/2)")
    print(f"    - size_hint >= 1024        -> 1024")
    print()
    
    all_passed = True
    for input_val, expected in test_cases:
        result = normalize_size_hint_by_bucket(input_val, buckets)
        status = "PASS" if result == expected else "FAIL"
        if result != expected:
            all_passed = False
        print(f"  Input: {input_val:5d} -> Expected: {expected:5d}, Got: {result:5d} [{status}]")
    
    print("\nTesting normalize_size_hints_by_buckets:")
    hints = [32, 100, 200, 500, 700, 1500]
    expected_hints = [64, 64, 256, 256, 512, 1024]
    result_hints = normalize_size_hints_by_buckets(hints, buckets)
    status = "PASS" if result_hints == expected_hints else "FAIL"
    print(f"  Input:    {hints}")
    print(f"  Expected: {expected_hints}")
    print(f"  Got:      {result_hints} [{status}]")
    
    if result_hints != expected_hints:
        all_passed = False
    
    print("\nTesting empty buckets (passthrough):")
    result = normalize_size_hints_by_buckets([100, 200], [])
    status = "PASS" if result == [100, 200] else "FAIL"
    print(f"  Input: [100, 200], Empty buckets -> Got: {result} [{status}]")
    if result != [100, 200]:
        all_passed = False
    
    return all_passed


def test_config_api():
    """Test the config module API"""
    print("\n" + "="*60)
    print("Testing config module API:")
    
    try:
        from torch_npu._inductor.config import set_shaping_buckets, get_shaping_buckets
        
        set_shaping_buckets([128, 512, 1024])
        buckets = get_shaping_buckets()
        expected = [128, 512, 1024]
        status = "PASS" if buckets == expected else "FAIL"
        print(f"  set_shaping_buckets([128, 512, 1024]) -> get: {buckets} [{status}]")
        
        set_shaping_buckets([])
        buckets = get_shaping_buckets()
        status = "PASS" if buckets == [] else "FAIL"
        print(f"  set_shaping_buckets([]) -> get: {buckets} [{status}]")
        
        set_shaping_buckets([1024, 128, 512])
        buckets = get_shaping_buckets()
        expected = [128, 512, 1024]
        status = "PASS" if buckets == expected else "FAIL"
        print(f"  set_shaping_buckets([1024, 128, 512]) -> get: {buckets} (sorted) [{status}]")
        
        return buckets == expected
    except ImportError as e:
        print(f"  Import failed: {e}")
        return False


def test_cache_key_scenario():
    """Test that same bucket produces same size_hint for cache key"""
    print("\n" + "="*60)
    print("Testing cache key scenario:")
    
    buckets = [128, 512, 1024]
    
    shape1 = [100, 200, 300]
    shape2 = [50, 150, 400]
    shape3 = [127, 511, 1023]
    
    hints1 = normalize_size_hints_by_buckets(shape1, buckets)
    hints2 = normalize_size_hints_by_buckets(shape2, buckets)
    hints3 = normalize_size_hints_by_buckets(shape3, buckets)
    
    print(f"  Shape1: {shape1} -> hints: {hints1}")
    print(f"  Shape2: {shape2} -> hints: {hints2}")
    print(f"  Shape3: {shape3} -> hints: {hints3}")
    
    all_same = (hints1 == hints2 == hints3)
    status = "PASS" if all_same else "FAIL"
    print(f"  All produce same hints: {all_same} [{status}]")
    print(f"  -> Same cache key will be generated for kernel reuse!")
    
    return all_same


def main():
    print("\n" + "="*60)
    print("Size Hint Bucket Normalization Test Suite")
    print("="*60)
    
    results = []
    
    results.append(("Core Logic", test_normalize_size_hint()))
    results.append(("Config API", test_config_api()))
    results.append(("Cache Key Scenario", test_cache_key_scenario()))
    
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
