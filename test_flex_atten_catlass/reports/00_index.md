# FlexAttention CATLASS FAI 报告索引

本目录记录 FlexAttention 到 CATLASS FAI 内部路径的分阶段验证材料。

## 阶段

- FAI-U0 基线可追踪性：`20260507_fai_u0_01_traceability_cleanup_report.md`
- FAI-U1 语义可用性：`20260507_fai_u1_01_semantic_usability_report.md`

## 输出目录

- `../results/`：机器可读 JSON 和简短 Markdown 结果摘要。
- `../logs/`：容器内运行命令的完整输出日志。
- `../artifacts/`：用于证明实际后端链路的关键生成文件。

每个阶段在容器内完成验证后，应独立提交并分别推送到 GitCode 与 GitHub。
