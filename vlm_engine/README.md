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

## 真实论文图表的读点模式

没有人工标定时，可用 `--prompt-style markers` 启用实验提示词。它要求识别标记中心、忽略刻度与误差条，以及把同一个符号旁的折行图例读成一个名称。该选项适用于单图和批量推理。

`--prompt-style staged` 是另一种自动模式。第一次模型调用读取轴标题、单位、刻度和按符号归组的图例，第二次根据原图和初读结果估计可见标记的坐标。它不需要人工标定文件。参见 [七图复测](benchmarks/automatic-seven/README.md)，默认提示词不变。

需要更高精度时，传入从原图标注的几何信息。模型逐条读取裁出的图例文字，像素算法只在绘图区寻找标记中心，再通过两个或更多线性刻度锚点换算坐标。标定时只参考图像中的绘图区、刻度与图例。

```bash
python -m vlm_engine.extract --image chart.png --calibration chart-calibration.json \
  --raw-output chart-raw.json --output chart-prediction.json
python -m vlm_engine.evaluate samples results --calibrations calibrations
```

批量模式从 `calibrations/<case>.json` 读取各图的标定。使用标定时输入为原始分辨率，因为锚点都是原图像素坐标，原点位于左上角。

| 字段 | 内容 |
| --- | --- |
| `plot` | 绘图区 `[左, 上, 右, 下]`，裁掉坐标轴与刻度文字 |
| `x_axis`、`y_axis` | 各含 `name`、`unit` 与 `ticks`。每个锚点是 `[像素位置, 刻度数值]` |
| `series` | 每条曲线提供 `legend` 文字裁剪框、标记 `rgb` 与像素半径 `radius` |
| 可选项 | `style` 为 `filled` 或 `hollow`，`color_tolerance` 为 RGB 距离阈值，`exclude` 为全图或当前曲线的排除框列表 |

`legend` 裁框应包含一个图例项的全部文字，裁掉前面的示意符号。原始输出保留每条图例的模型回复。透明度低或不同曲线重叠时可能漏检。空心标记检测会检查轮廓是否从多个相对方向包围标记中心，并在约一个标记半径的同系列横向窗口内保留响应最高的候选点。横坐标非常接近的两个空心标记可能合并，严重遮挡也可能导致漏检。

## 用同一套容差比较 CV 与 VLM

已有预测时，将每张图的结果保存为 `<case>.json`。两组在同一份真值和标定上分别评分。

```bash
python -m vlm_engine.evaluate samples cv-score --predictions cv-results \
  --scoring-calibrations calibrations
python -m vlm_engine.evaluate samples vlm-score --predictions vlm-results \
  --scoring-calibrations calibrations
```

标定目录里的 `<case>.json` 只需提供 `x_axis.ticks` 和 `y_axis.ticks`。已有几何标定文件可以直接复用。横坐标容差为标注刻度跨度的 1%，纵坐标容差为 5%。在同名曲线内，优先配对横坐标最接近的点，每个点最多用一次。配对完成后才检查纵坐标误差。

每张图的 `tolerance_score` 包含实际容限、命中点数、未恢复点数和未匹配预测数，`tolerance_totals` 汇总点数。预测缺失或校验失败的图也计入真值分母。原有精确评分字段继续保留。该参数也能在推理时同时开启容差评分。

加入 `--point-details` 后，每张图报告中的 `tolerance_score.point_details` 会列出每个真值点和未匹配的预测。配对成功时，`delta` 记录预测值减真值的横纵坐标偏差。状态 `within_tolerance`、`outside_y_tolerance` 和 `missing` 分别表示点在容差内、配对后纵坐标超出容差和缺少配对点。预测读取失败的样本保留错误信息，并将该图的真值点标为缺失。

```bash
python -m vlm_engine.evaluate samples cv-details --predictions cv-results \
  --scoring-calibrations calibrations --point-details
```
