# 可信重建与纠错

负责人：谢雨函

输入同一张折线图的 CV 和 VLM 预测，输出可用于画线的已对齐点，以及带原始读数、像素和原因的待复核记录。首版处理横纵轴均为线性刻度的单面板折线图。核验过程只用预测和可选刻度标定。示例结果见 [hill_b.json](examples/hill_b.json)。

新版 CV 配合自动和人工辅助 VLM 的结果见 [七图逐点复测](benchmarks/seven/README.md)，包含 14 份报告、复现命令和演示数据导出方式。下方单图示例保留最初的内置 OCR 结果。

## 运行

在仓库根目录运行。已有两份预测时，只需要 Python 和仓库中的 `vlm_engine` 解析、评分代码。

```bash
python -m verification --cv cv.json --vlm vlm.json --output result.json
```

也可直接传入两个解析后的字典。

```python
from verification import verify

report = verify(cv, vlm, sample_id="hill_b")
```

两个输入沿用根目录的 `chart_type`、`x_axis`、`y_axis`、`series[].name` 和 `points[].x/y`。兼容 CV 的 `legend_label`、`x_val/y_val` 及 `x_px/y_px`。如果输入带有样本 ID 或图像尺寸，程序会检查双方提供的值是否冲突。缺少 ID 时由调用方保证来自同一张图。

## 复现论文样例

将团队的 `marker.zip` 解压到 `marker/`。第一步使用 CV 环境和内置 OCR，第二步读取评测包中的 guided 模式预测。只需核验已有结果时可以跳过第一步并指定现成的 CV 文件。

```bash
python cv_engine/pipeline.py marker/original/samples/hill_b/chart.png --ocr builtin --out cv.json
python -m verification --sample-id hill_b --cv cv.json \
  --vlm marker/original/runs/guided/predictions/hill_b.json \
  --calibration marker/original/calibrations/hill_b.json --output hill_b.json
python -m unittest verification.test_align
```

示例中的 `image_path` 相对于评测包解压目录。原图来自 Hill 等人，eLife 2019，图 5B。[论文](https://doi.org/10.7554/eLife.45545) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

这次 CV 输出 14 个点，VLM 输出 25 个点。CV 把红线识别成了两段相互重叠的结果，分别标为 `Iw` 和 `ooe`。前者有 11 个点与 `Gfap Smo CKO` 一致，后者有 3 个重复候选。最终得到 11 对对齐点，另外 17 条待复核记录包括 3 个竞争候选、红线上缺少 CV 对应的 2 个点和整条 WT 曲线的 12 个 VLM 点。按标定容差对照独立真值，已对齐的 11 对均命中，覆盖 26 个真值点中的 11 个。

## 接入界面和评测

| 字段 | 用法 |
| --- | --- |
| `series[].points` | 按 x 排序的已对齐点。取 CV 坐标，名称优先采用 VLM 图例。评测脚本可按公共接口直接读取。 |
| `aligned_points[]` | 每对保留 `cv`、`vlm`、`delta` 和曲线匹配方式 `match`。偏差按 VLM 减 CV 计算。 |
| `disputed_points[]` | 读取 `reason_code` 做筛选、`reason` 做展示。缺失的一侧为 `null`。纵坐标冲突时保留双方和偏差，记为一条争议。 |
| `cv`、`vlm` 点对象 | `series_index` 和 `point_index` 从 0 开始，可回查输入。原图左上角为原点。缺少像素时用 CV 线性映射反推并标记 `projected: true`。两项像素都有值时才在原图标点。 |
| `summary`、`tolerances`、`warnings` | 查看两路输入数量、配对和争议记录数、原因计数、实际容差与来源、轴单位差异。 |

每个输入点在对齐和争议两张明细表中合计出现一次。待复核包含单路读数，界面可单独绘制。两路一致表示通过本次比较，准确率另用真值评测。

## 配对规则

1. 两路都写明单位且单位冲突，或 CV 的坐标映射无效时，将相关读数列为待复核。单位先做 Unicode NFKC 规范化，保留大小写，允许 `mm3` 与 `mm³` 对齐。原始拼写不同或单侧缺单位时记录警告。
2. 默认横轴、纵轴容差分别为跨度的 1% 和 5%。传入 `--calibration` 时复用项目评分函数读取刻度跨度。否则依次采用 CV 刻度、轴的 `value_range`、两路预测中较小的非零跨度。缺少跨度时要求数值相等。标定文件只用于确定容差。
3. 优先配对双方各自唯一的同名曲线，比较名称时统一字符格式、大小写和空白。余下曲线尝试按轨迹匹配，至少 3 对点同时满足横纵容差，且覆盖较短曲线至少三分之二的点。双方都唯一优先选择对方时才配对，防止重复片段抢占同一条曲线。
4. 同一曲线内先按 x 找容差内相互唯一最近的点，再核对 y。等距候选、缺失坐标、单路点和超出纵向容差的点进入待复核列表。
