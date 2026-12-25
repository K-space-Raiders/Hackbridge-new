# 自动化评测

负责人：陈鸿睿

存放曲线匹配、误差指标、基线对比和消融实验的代码。

## 跨路径 benchmark

benchmark.py 可同时评测 CV、VLM、融合结果和消融版本。每种方法传入一个结果目录或带 sample_id 的 JSONL 文件；重复 --predictions NAME=PATH 即可生成同一数据集上的并列报告。结果保留逐样本错误、按难度和按压缩/遮挡/交叉条件汇总，以及误差最大的样本，便于比较基线和消融项。

```sh
python -m datasets.generate datasets/generated --count 60 --seed 42
python -m evaluation.benchmark \
  --samples datasets/generated/test \
  --calibrations datasets/calibrations \
  --predictions cv=outputs/cv \
  --predictions vlm=outputs/vlm \
  --predictions fused=outputs/fused \
  --output outputs/benchmark.json
```

预测可沿用 VLM 当前每样本一个 JSON 文件的方式，也可写成 JSONL；JSONL 的每行需含 sample_id。CV 当前 x_val/y_val 或 x_px/y_px 等字段别名会归一化，公共数值字段仍是 x/y。CV OCR 未识别的空轴名/单位会转换为共享 JSON 约定中的 null。

曲线匹配默认要求图例名称与 main 的评分器完全一致，再用匈牙利算法做一对一分配；这能稳定处理曲线交叉，并将 OCR 图例错误计为漏检/多检。需要单独评估不看名称的几何对应时，可使用 --series-matching geometry，按整条轨迹在共同横坐标范围内插值计算代价。序列内用单调动态规划按 x 容差配对点，避免贪心重复使用邻近点。默认容差沿用现有 VLM 评测约定：横坐标为真值跨度的 1%，纵坐标为 5%。

使用 --calibrations 时，容差从每张图对应的 sample_id.json 刻度锚点读取，按 x 轴刻度值跨度的 1% 和 y 轴刻度值跨度的 5% 计算；不传时回退到真值范围或真值点跨度。

报告包含点级 precision、recall、F1、绝对坐标误差、归一化 y-MAE、坐标轴标签命中率、漏检/误检和序列对应关系。空值点仍计入“预测点”及“未匹配预测”，但不能算作容差命中。by_condition 提供 clean/compression/occlusion/crossing/combined 分组；分别传入 CV、VLM、fusion 和 ablation 预测目录即可完成对比与消融评测。

precision/recall/F1 按点数汇总（micro）；绝对坐标误差和归一化 y-MAE 先逐样本计算再取均值（macro）。容差优先使用真值坐标轴 value_range；旧样本未提供时，回退到真值点的数值跨度。若预测中提供 x_px/y_px，报告还会给出像素重投影误差；VLM 未提供像素坐标时该项为 null。

建议先固定一份 test manifest 和随机种子；用 clean 作为基础集，再逐项比较 compression、occlusion、crossing，最后报告 combined。另用真实论文图表留出独立人工标注集，避免合成数据结果高估实际表现。

七张论文图的新版 CV、VLM 和双路核验对比见 [逐图对比报告](seven_chart_comparison.md)。
