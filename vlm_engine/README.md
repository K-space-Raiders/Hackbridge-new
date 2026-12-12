# 多模态图表解析

负责人：钟振锋

这个基线从二维线性折线图中提取有显式标记的数据点。默认使用 Qwen2.5-VL-3B-Instruct 的 MLX 4-bit 权重，视觉推理在本地运行。

## 在 Apple Silicon 上运行样例

在仓库根目录执行以下命令。样例使用 Python 3.12，首次运行会下载模型权重；已有权重时可在最后一条命令加上 `--model /path/to/weights`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r vlm_engine/requirements.txt
demo_dir="$(mktemp -d)"
python -m vlm_engine.make_demo "$demo_dir"
python -m vlm_engine.extract --image "$demo_dir/chart.png" \
  --raw-output "$demo_dir/raw.txt" --output "$demo_dir/predicted.json"
ls "$demo_dir"
```

样例生成两条曲线、八个标记点，以及同格式的真值 `expected.json`。可以用 `diff -u "$demo_dir/expected.json" "$demo_dir/predicted.json"` 查看文本差异。真实评测应按曲线和点匹配，单独统计坐标误差、漏点和多出的点。

## JSON 接口

- `chart_type` 为 `"line"`。
- `x_axis`、`y_axis` 各包含 `name`、`unit` 和 `scale`，其中 `scale` 为 `"linear"`。
- `series` 是曲线数组。每条曲线包含 `name` 和 `points`，每个点包含数值 `x`、`y`。无法读出的值用 `null` 表示，百分比坐标沿用图上刻度，例如 `70` 表示纵轴的 `70%`。
- JSON 校验只检查格式与字段类型。像素坐标与置信度留给后续模块补充。

`--raw-output` 会在 JSON 校验前保存模型文本，便于诊断解析失败。已有模型文本时，可用普通 Python 运行 `python -m vlm_engine.extract --replay raw.txt`，复查 JSON 接口无需加载权重。

模型及运行时文档：[Qwen2.5-VL 4-bit 权重](https://huggingface.co/mlx-community/Qwen2.5-VL-3B-Instruct-4bit) · [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm)。

## 首轮实测

在 Apple Silicon、macOS 27.2.1、Python 3.12 上用本地 Qwen2.5-VL-3B 4-bit 权重运行了上述合成样例。按图例与 x 值匹配后，8 个标记点的 x、y 都与真值一致。模型原文把 `%` 留在纵轴名称中，解析时将名称末尾的显式百分号单位拆到 `unit`。最终 JSON 与真值一致。此结果只覆盖这一张清晰的合成图。

## 批量评测

在仓库根目录运行。每个样本目录提供 `chart.png` 和符合上述接口的 `expected.json`，即可替换成评测组的样本。

```bash
suite_dir="$(mktemp -d)"
python -m vlm_engine.make_demo "$suite_dir/samples" --suite
python -m vlm_engine.evaluate "$suite_dir/samples" "$suite_dir/baseline"
python -m vlm_engine.evaluate "$suite_dir/samples" "$suite_dir/upscaled" --min-image-side 420
```

每次批量推理只加载一次模型。输出目录必须是新目录，内含 `report.json`、`predictions/<case>.json` 和 `raw/<case>.txt`。已有来自 CV 或 VLM 的结果时，可以用同一条命令加 `--predictions <目录>` 离线评分，该目录需提供每个样本的 `<case>.json`。

评测按图例名称和 x 值精确匹配。逐图报告漏点、多余点、重复导致的歧义点、y 空值和匹配点的平均绝对 y 误差。没有可匹配点时，误差为 `null`。轴字段和图例也单独核对。无效或缺失的预测会记入报告并使命令返回非零退出码。通过 `--min-image-side` 可等比放大短边不足指定像素的输入，单图命令也支持该参数。

在 Apple Silicon 上用相同的 Qwen2.5-VL-3B 4-bit 权重实测，三张合成图各有 8 个标记点。

| 样本 | 默认完全正确点数 | 短边至少 420 像素 |
| --- | ---: | ---: |
| 清晰图 | 8/8 | 8/8 |
| 交叉图 | 8/8 | 8/8 |
| 低分辨率图（320×210） | 0/8 | 8/8 |

低分辨率原图只输出一条无名曲线的四个点，无法按图例匹配。放大后两条曲线与轴字段均恢复。该结果来自三张合成样本。
