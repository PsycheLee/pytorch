#!/usr/bin/env python3
"""
自动迁移脚本 - 从monkey patch模式迁移到扩展类模式

这个脚本帮助完成从inductor_patch/ir.py的monkey patch模式
到ir_extensions/扩展类模式的迁移。

使用方式：
    # 方式1：自动迁移（推荐）
    python migrate_to_extended_ir.py

    # 方式2：查看迁移状态
    python migrate_to_extended_ir.py --check

    # 方式3：回滚到monkey patch模式
    python migrate_to_extended_ir.py --rollback
"""
import os
import sys
import shutil
import argparse
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

# 备份目录
BACKUP_DIR = PROJECT_ROOT / "torch_npu" / "_inductor" / "ascend_npu_ir" / "backups"

# 需要备份的文件
FILES_TO_BACKUP = [
    "torch_npu/_inductor/ascend_npu_ir/ascend_npu_ir/npu/npu_inductor_plugin.py",
    "torch_npu/_inductor/ascend_npu_ir/ascend_npu_ir/npu/codegen/mlir.py",
    "torch_npu/_inductor/ascend_npu_ir/ascend_npu_ir/npu/inductor_patch/ir.py",
]

# 迁移文件映射
MIGRATION_MAP = {
    "npu/npu_inductor_plugin.py": "npu/npu_inductor_plugin_updated.py",
    "npu/codegen/mlir.py": "npu/codegen/mlir_updated.py",
}

def check_migration_status():
    """检查迁移状态"""
    print("=" * 60)
    print("Migration Status Check")
    print("=" * 60)

    # 检查扩展类模块是否存在
    ir_extensions_dir = PROJECT_ROOT / "torch_npu" / "_inductor" / "ascend_npu_ir" / "ascend_npu_ir" / "npu" / "ir_extensions"
    if ir_extensions_dir.exists():
        print("✓ ir_extensions module exists")
    else:
        print("✗ ir_extensions module NOT found")

    # 检查更新后的文件是否存在
    for src, dst in MIGRATION_MAP.items():
        src_path = PROJECT_ROOT / "torch_npu" / "_inductor" / "ascend_npu_ir" / "ascend_npu_ir" / src
        dst_path = PROJECT_ROOT / "torch_npu" / "_inductor" / "ascend_npu_ir" / "ascend_npu_ir" / dst
        
        if dst_path.exists():
            print(f"✓ {dst} exists")
        else:
            print(f"✗ {dst} NOT found")

    # 检查环境变量
    use_extended_ir = os.getenv('ANIR_USE_EXTENDED_IR', '1')
    print(f"\nEnvironment: ANIR_USE_EXTENDED_IR={use_extended_ir}")

    # 检查备份
    if BACKUP_DIR.exists():
        print(f"✓ Backup directory exists: {BACKUP_DIR}")
    else:
        print("✗ No backup directory found")

    print("=" * 60)

def backup_files():
    """备份原始文件"""
    print("\n=== Backing up original files ===")
    
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    
    for file_path in FILES_TO_BACKUP:
        src = PROJECT_ROOT / file_path
        dst = BACKUP_DIR / Path(file_path).name
        
        if not src.exists():
            print(f"✗ Source file not found: {file_path}")
            continue
        
        # 如果备份已存在，跳过
        if dst.exists():
            print(f"⊙ Backup already exists: {dst.name}")
            continue
        
        shutil.copy2(src, dst)
        print(f"✓ Backed up: {dst.name}")

def apply_migration():
    """应用迁移"""
    print("\n=== Applying migration ===")

    for src, dst in MIGRATION_MAP.items():
        src_path = PROJECT_ROOT / "torch_npu" / "_inductor" / "ascend_npu_ir" / "ascend_npu_ir" / src
        dst_path = PROJECT_ROOT / "torch_npu" / "_inductor" / "ascend_npu_ir" / "ascend_npu_ir" / dst
        
        if not src_path.exists():
            print(f"✗ Source file not found: {src}")
            continue
        
        if not dst_path.exists():
            print(f"✗ Destination file not found: {dst}")
            continue
        
        # 备份原始文件
        if dst_path.exists():
            backup_path = BACKUP_DIR / f"{dst_path.name}.pre-migration"
            shutil.copy2(dst_path, backup_path)
        
        # 应用迁移
        shutil.copy2(src_path, dst_path)
        print(f"✓ Migrated: {dst}")

def rollback_migration():
    """回滚迁移"""
    print("\n=== Rolling back migration ===")

    if not BACKUP_DIR.exists():
        print("✗ No backup directory found")
        return False

    # 恢复备份文件
    for file_path in FILES_TO_BACKUP:
        backup_file = BACKUP_DIR / Path(file_path).name
        target_file = PROJECT_ROOT / file_path
        
        if not backup_file.exists():
            print(f"✗ Backup not found: {backup_file.name}")
            continue
        
        shutil.copy2(backup_file, target_file)
        print(f"✓ Restored: {Path(file_path).name}")

    # 设置环境变量
    print("\n=== Setting environment ===")
    print("Set ANIR_USE_EXTENDED_IR=0 to use monkey patch mode")
    print("Or unset ANIR_USE_EXTENDED_IR to use extended IR mode (default)")

    return True

def set_environment():
    """设置环境变量"""
    print("\n=== Setting environment ===")
    
    # 创建环境配置文件
    env_file = PROJECT_ROOT / "torch_npu" / "_inductor" / "ascend_npu_ir" / "ascend_npu_ir" / ".env"
    
    with open(env_file, 'w') as f:
        f.write("# ANIR Extended IR Configuration\n")
        f.write("# Set to 0 to use monkey patch mode\n")
        f.write("# Set to 1 to use extended IR mode (default)\n")
        f.write("ANIR_USE_EXTENDED_IR=1\n")
    
    print(f"✓ Created environment file: {env_file}")
    print("Source this file to apply settings:")
    print(f"  source {env_file}")

def run_tests():
    """运行测试"""
    print("\n=== Running tests ===")
    
    test_script = PROJECT_ROOT / "torch_npu" / "_inductor" / "ascend_npu_ir" / "ascend_npu_ir" / "npu" / "ir_extensions" / "test_ir_extensions.py"
    
    if not test_script.exists():
        print(f"✗ Test script not found: {test_script}")
        return False

    import subprocess
    result = subprocess.run(
        [sys.executable, str(test_script)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True
    )
    
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    
    return result.returncode == 0

def main():
    parser = argparse.ArgumentParser(
        description="Migrate from monkey patch mode to extended IR mode"
    )
    parser.add_argument(
        '--check',
        action='store_true',
        help='Check migration status'
    )
    parser.add_argument(
        '--rollback',
        action='store_true',
        help='Rollback migration'
    )
    parser.add_argument(
        '--test',
        action='store_true',
        help='Run tests after migration'
    )
    parser.add_argument(
        '--skip-backup',
        action='store_true',
        help='Skip backup step'
    )

    args = parser.parse_args()

    if args.check:
        check_migration_status()
        return 0

    if args.rollback:
        success = rollback_migration()
        return 0 if success else 1

    # 执行迁移
    print("=" * 60)
    print("ANIR Extended IR Migration")
    print("=" * 60)

    if not args.skip_backup:
        backup_files()
    else:
        print("⊙ Skipping backup step")

    apply_migration()
    set_environment()

    print("\n=== Migration completed ===")
    print("\nNext steps:")
    print("1. Review migrated files")
    print("2. Run tests: python migrate_to_extended_ir.py --test")
    print("3. If tests pass, commit changes")
    print("4. If tests fail, rollback: python migrate_to_extended_ir.py --rollback")

    if args.test:
        success = run_tests()
        if success:
            print("\n✓ All tests passed!")
        else:
            print("\n✗ Some tests failed!")
        return 0 if success else 1

    return 0

if __name__ == '__main__':
    sys.exit(main())
