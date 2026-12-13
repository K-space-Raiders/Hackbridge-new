# 自动化评测

负责人：陈鸿睿

存放曲线匹配、误差指标、基线对比和消融实验的代码。

## 跨路径 benchmark

benchmark.py 可同时评测 CV、VLM、融合结果和消融版本。每种方法传入一个结果目录或带 sample_id 的 JSONL 文件；重复 --predictions NAME=PATH 即可生成同一数据集上的并列报告。结果保留逐样本错误、按难度和按压缩/遮挡/交叉条件汇总，以及误差最大的样本，便于比较基线和消融项。

```sh
python -m datasets.generate datasets/generated --count 60 --seed 42
python -m evaluation.benchmark \
  --samples datasets/generated/test \
  --predictions cv=outputs/cv \
  --predictions vlm=outputs/vlm \
  --predictions fused=outputs/fused \
  --output outputs/benchmark.json
```

预测可沿用 VLM 当前每样本一个 JSON 文件的方式，也可写成 JSONL；JSONL 的每行需含 sample_id。CV 当前 x_val/y_val 或 x_px/y_px 等字段别名会归一化，公共数值字段仍是 x/y。

曲线匹配先按整条轨迹在共同横坐标范围内插值，计算全局代价，再用匈牙利算法做一对一序列分配，并给缺失/多余序列留出虚拟匹配。该步骤避免曲线在交叉点附近只按局部最近距离交换身份。匹配到序列后，用单调动态规划按横坐标配对点，避免贪心重复使用邻近点。默认容差沿用现有 VLM 评测约定：横坐标为真值跨度的 1%，纵坐标为 5%。

报告包含点级 precision、recall、F1、绝对坐标误差、归一化 y-MAE、坐标轴标签命中率、漏检/误检和序列对应关系。by_condition 提供 clean/compression/occlusion/crossing/combined 分组；分别传入 CV、VLM、fusion 和 ablation 预测目录即可完成对比与消融评测。

precision/recall/F1 按点数汇总（micro）；绝对坐标误差和归一化 y-MAE 先逐样本计算再取均值（macro）。容差优先使用真值坐标轴 value_range；旧样本未提供时，回退到真值点的数值跨度。若预测中提供 x_px/y_px，报告还会给出像素重投影误差；VLM 未提供像素坐标时该项为 null。

建议先固定一份 test manifest 和随机种子；用 clean 作为基础集，再逐项比较 compression、occlusion、crossing，最后报告 combined。另用真实论文图表留出独立人工标注集，避免合成数据结果高估实际表现。
