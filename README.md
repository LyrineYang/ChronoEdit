# ChronoEdit Batch Package

该目录包含批量运行 ChronoEdit 推理所需的最小文件：

- `batch_run_chronoedit.py`：批处理脚本，自动读取 `merged_data.json`、查找图像并并发调用 ChronoEdit。
- `merged_data.json`：500 条样本（含 relax/strict prompt、图像路径等）。
- `images/`：每条样本的输入图像。
- `videos/`：参考视频（用于后续评估，不会作为 ChronoEdit 输入）。

## 使用步骤
1. 将此文件夹与 `ChronoEdit/` 仓库放在同一级目录，例如：
   ```
   /data/
     ChronoEdit/
     chronoedit_batch_upload/
   ```
2. 在服务器上进入该目录：
   ```bash
   cd /data/chronoedit_batch_upload
   ```
3. 运行批处理脚本（示例：使用 relax prompt，双路并行，默认 LoRA + 时间推理已开启）：
   ```bash
   python batch_run_chronoedit.py \
     --chronoedit-root ../ChronoEdit \
     --model-path ../ChronoEdit/checkpoints/ChronoEdit-14B-Diffusers \
     --prompt-type relax \
     --concurrency 2 \
     --offload-model \
     --skip-existing
   ```
4. 生成结果会保存在 `chronoedit_outputs/`（自动创建），并在 `results.jsonl` 中记录运行信息。

如需只跑单路或修改 ID 范围，可使用 `--concurrency 1`、`--id-start/--id-end`、`--limit` 等参数。
