"""
ACLGraph 测试结果统计与报表导出模块。

在每个测试方法中记录算子测试结果（PASS/FAIL/ERROR/SKIP），
测试完成后导出 CSV / Markdown / JSON 格式的报表。
"""

import csv
import json
import os
from datetime import datetime


class AclgraphTestReport:
    """收集并导出算子测试结果。"""

    def __init__(self):
        self.results = []

    def record(self, op_name, source, test_mode, status, error_msg=None):
        """
        记录一个算子的测试结果。

        Args:
            op_name: 算子名称，如 "aten::mm" 或 "npu::npu_gelu"
            source: 来源，"official" 或 "custom"
            test_mode: 测试模式，"make_graphed" / "graph_capture" / "graph_capture_bwd"
            status: 状态，"PASS" / "FAIL" / "ERROR" / "SKIP"
            error_msg: 如果失败/错误，记录实时报错信息
        """
        self.results.append({
            "op_name": op_name,
            "source": source,
            "test_mode": test_mode,
            "status": status,
            "error_msg": error_msg or "",
        })

    def _get_output_dir(self):
        """获取报表输出目录，支持环境变量覆盖。"""
        return os.environ.get("ACLGRAPH_REPORT_DIR", os.getcwd())

    def _summary_counts(self):
        total = len(self.results)
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        errors = sum(1 for r in self.results if r["status"] == "ERROR")
        skipped = sum(1 for r in self.results if r["status"] == "SKIP")
        return total, passed, failed, errors, skipped

    def export_csv(self, path=None):
        """导出 CSV 格式报表。"""
        if path is None:
            path = os.path.join(self._get_output_dir(), "aclgraph_test_report.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "op_name", "source", "test_mode", "status", "error_msg"
            ])
            writer.writeheader()
            writer.writerows(self.results)
        print(f"[AclgraphReport] CSV exported to {path}")

    def export_markdown(self, path=None):
        """导出 Markdown 格式报表。"""
        if path is None:
            path = os.path.join(self._get_output_dir(), "aclgraph_test_report.md")
        total, passed, failed, errors, skipped = self._summary_counts()
        with open(path, "w", encoding="utf-8") as f:
            f.write("# ACLGraph 算子测试报告\n\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**总计: {total}** | 通过: {passed} | 失败: {failed} | "
                    f"错误: {errors} | 跳过: {skipped}\n\n")

            # 失败/错误列表（醒目展示）
            fail_error = [r for r in self.results if r["status"] in ("FAIL", "ERROR")]
            if fail_error:
                f.write("## 失败和错误的算子\n\n")
                f.write("| 算子名 | 来源 | 测试模式 | 状态 | 报错信息 |\n")
                f.write("|--------|------|----------|------|----------|\n")
                for r in fail_error:
                    err = r["error_msg"].replace("\n", " ").replace("|", "\\|")
                    if len(err) > 200:
                        err = err[:200] + "..."
                    f.write(f"| {r['op_name']} | {r['source']} | "
                            f"{r['test_mode']} | {r['status']} | {err} |\n")
                f.write("\n")

            # 完整列表
            f.write("## 完整测试结果\n\n")
            f.write("| 算子名 | 来源 | 测试模式 | 状态 | 报错信息 |\n")
            f.write("|--------|------|----------|------|----------|\n")
            for r in self.results:
                err = r["error_msg"].replace("\n", " ").replace("|", "\\|")
                if len(err) > 200:
                    err = err[:200] + "..."
                f.write(f"| {r['op_name']} | {r['source']} | "
                        f"{r['test_mode']} | {r['status']} | {err} |\n")
        print(f"[AclgraphReport] Markdown exported to {path}")

    def export_json(self, path=None):
        """导出 JSON 格式报表。"""
        if path is None:
            path = os.path.join(self._get_output_dir(), "aclgraph_test_report.json")
        total, passed, failed, errors, skipped = self._summary_counts()
        data = {
            "generated_at": datetime.now().isoformat(),
            "summary": {
                "total": total,
                "passed": passed,
                "failed": failed,
                "errors": errors,
                "skipped": skipped,
            },
            "results": self.results,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"[AclgraphReport] JSON exported to {path}")

    def export_all(self, output_dir=None):
        """导出所有格式的报表。"""
        if output_dir is None:
            output_dir = self._get_output_dir()
        os.makedirs(output_dir, exist_ok=True)
        self.export_csv(os.path.join(output_dir, "aclgraph_test_report.csv"))
        self.export_markdown(os.path.join(output_dir, "aclgraph_test_report.md"))
        self.export_json(os.path.join(output_dir, "aclgraph_test_report.json"))

    def print_summary(self):
        """打印测试汇总到控制台。"""
        total, passed, failed, errors, skipped = self._summary_counts()
        print(f"\n{'=' * 70}")
        print(f"  ACLGraph Test Summary: {passed}/{total} passed, "
              f"{failed} failed, {errors} errors, {skipped} skipped")
        print(f"{'=' * 70}")
        fail_error = [r for r in self.results if r["status"] in ("FAIL", "ERROR")]
        if fail_error:
            print("\n  Failed/Error operators:")
            for r in fail_error:
                err_short = r["error_msg"].split("\n")[0][:120]
                print(f"    [{r['status']}] {r['op_name']}: {err_short}")
        print()


# 全局 report 实例，供测试文件 import 使用
_report = AclgraphTestReport()
