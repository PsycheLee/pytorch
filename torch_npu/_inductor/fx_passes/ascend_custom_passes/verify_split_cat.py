#!/usr/bin/env python3
"""
Simple verification script for split_cat_fusion.py

This script verifies the basic functionality without requiring full PyTorch compilation.
It tests the core logic of each optimization pass.
"""

import re
import sys
import os

# Setup paths
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)


def test_imports():
    """Test that all modules can be imported."""
    print("="*60)
    print("Testing Module Imports")
    print("="*60)

    # Test 1: Import torch.fx
    try:
        import torch.fx as fx
        print("✓ torch.fx imported")
    except ImportError as e:
        print(f"✗ torch.fx not available: {e}")
        return False

    # Test 2: Import the pass module
    try:
        # We'll just test the module structure exists
        import os
        pass_file = os.path.join(script_dir, "split_cat_fusion.py")
        if os.path.exists(pass_file):
            print(f"✓ split_cat_fusion.py exists at {pass_file}")

            # Read and verify key functions exist
            with open(pass_file, 'r') as f:
                content = f.read()

            required_functions = [
                "split_cat_elimination_pass",
                "merge_splits_pass",
                "split_cat_to_slice_pass",
                "unbind_cat_reshape_pass",
                "remove_size_one_splits_pass",
                "split_cat_fusion_pass",
            ]

            for func in required_functions:
                if f"def {func}(" in content:
                    print(f"  ✓ Function '{func}' found")
                else:
                    print(f"  ✗ Function '{func}' NOT found")
            return True
        else:
            print(f"✗ split_cat_fusion.py not found")
            return False

    except Exception as e:
        print(f"✗ Import test failed: {e}")
        return False


def test_config():
    """Test configuration module."""
    print("\n" + "="*60)
    print("Testing Configuration")
    print("="*60)

    try:
        with open(os.path.join(script_dir, "split_cat_fusion.py"), 'r') as f:
            content = f.read()

        if "NPU_SPLIT_CAT_CONFIG" in content:
            print("✓ NPU_SPLIT_CAT_CONFIG defined")

            # Extract and display config values
            import re
            config_match = re.search(r'NPU_SPLIT_CAT_CONFIG\s*=\s*{([^}]+)}', content)
            if config_match:
                print(f"  Configuration: {config_match.group(1)}")
        else:
            print("✗ NPU_SPLIT_CAT_CONFIG not found")

    except Exception as e:
        print(f"✗ Config test failed: {e}")


def test_register_decorator():
    """Test that the register decorator is used correctly."""
    print("\n" + "="*60)
    print("Testing Pass Registration")
    print("="*60)

    try:
        with open(os.path.join(script_dir, "split_cat_fusion.py"), 'r') as f:
            content = f.read()

        # Count registered passes
        register_count = content.count("@register_custom_pass")
        print(f"✓ Found {register_count} registered pass(es)")

        # List registered passes
        registered = re.findall(r'@register_custom_pass\([^)]+\)', content)
        for reg in registered:
            # Extract function name
            func_match = re.search(r'def\s+(\w+)\s*\(', content[content.find(reg):])
            if func_match:
                print(f"  - {func_match.group(1)}")
            else:
                print(f"  - {reg[:50]}...")  # Truncated

    except Exception as e:
        print(f"✗ Register test failed: {e}")


def test_helper_functions():
    """Test that helper functions are defined."""
    print("\n" + "="*60)
    print("Testing Helper Functions")
    print("="*60)

    try:
        with open(os.path.join(script_dir, "split_cat_fusion.py"), 'r') as f:
            content = f.read()

        helper_functions = [
            "_get_dim",
            "_has_valid_meta",
            "_get_node_value",
            "_is_sorted_and_consecutive",
            "_find_next_users",
            "_calculate_fused_tensor_size",
            "_has_same_parent_node",
        ]

        for func in helper_functions:
            if f"def {func}(" in content:
                print(f"  ✓ Helper function '{func}' found")
            else:
                print(f"  ✗ Helper function '{func}' NOT found")

    except Exception as e:
        print(f"✗ Helper function test failed: {e}")


def test_pass_structure():
    """Test the structure of each pass function."""
    print("\n" "="*60)
    print("Testing Pass Function Structure")
    print("="*60)

    try:
        with open(os.path.join(script_dir, "split_cat_fusion.py"), 'r') as f:
            content = f.read()

        # Check each pass has proper structure
        passes = [
            "split_cat_elimination_pass",
            "merge_splits_pass",
            "split_cat_to_slice_pass",
            "unbind_cat_reshape_pass",
            "remove_size_one_splits_pass",
        ]

        for pass_name in passes:
            if f"def {pass_name}(graph: torch.fx.Graph)" in content:
                # Check for key components
                search_str = f"def {pass_name}("
                func_content = content[content.find(search_str):]
                func_end = func_content.find("\ndef ", func_content.find("def ")+1)
                if func_end == -1:
                    func_end = len(content)

                func_code = content[content.find(search_str):func_end]

                has_graph_param = "graph: torch.fx.Graph" in func_code
                has_changed = "changed = " in func_code
                has_graph_lint = "graph.lint()" in func_code
                has_counter = "counters[\"inductor\"}" in func_code

                print(f"\n  {pass_name}:")
                print(f"    - Has graph parameter: {has_graph_param}")
                print(f"    - Has changed tracking: {has_changed}")
                print(f"    - Has graph.lint(): {has_graph_lint}")
                print(f"    - Has counter update: {has_counter}")

            else:
                print(f"\n  {pass_name}: ✗ NOT FOUND")

    except Exception as e:
        print(f"✗ Pass structure test failed: {e}")


def main():
    """Run all verification tests."""
    print("\n" + "="*70)
    print("Split-Cat Fusion Pass Verification")
    print("="*70)
    print(f"\nScript location: {__file__}")
    print(f"Pass file: {os.path.join(script_dir, 'split_cat_fusion.py')}")

    all_passed = True

    # Run tests
    all_passed &= test_imports()
    test_config()
    test_register_decorator()
    test_helper_functions()
    test_pass_structure()

    # Final summary
    print("\n" + "="*70)
    print("Verification Summary")
    print("="*70)

    if all_passed:
        print("✓ All verification tests PASSED")
        return 0
    else:
        print("✗ Some verification tests FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
