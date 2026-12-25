# Graph2Sci 七图 CV 复测

输入来自 K-space-Raiders/Hackbridge-new 的演示分支 867d909，基础代码为 main 9393ef1。使用 macOS Vision 和实验性标记检测。预测阶段只使用图像，未手填坐标或图例。predictions 中每图一份 JSON，image_path 相对 app/hill_b。

## 结果

使用仓库 vlm_engine.scoring.score_tolerant 对同名曲线按最近横坐标一对一配对。横轴容差为跨度的 1%，纵轴为 5%。漏点按未命中真值统计，未匹配预测指没有配对的预测点。本次所有配对均在纵轴容差内。

| 图 | 命中 / 真值 | 漏点 | 未匹配预测 | 覆盖率 |
|---|---:|---:|---:|---:|
| hill_b | 26 / 26 | 0 | 0 | 100% |
| lim_b | 12 / 12 | 0 | 0 | 100% |
| lim_d | 10 / 12 | 2 | 0 | 83.3% |
| liu_c | 8 / 10 | 2 | 0 | 80.0% |
| e24063_4 | 9 / 12 | 3 | 0 | 75.0% |
| e47188_6d | 10 / 10 | 0 | 0 | 100% |
| e47188_6e | 10 / 10 | 0 | 0 | 100% |
| 合计 | 85 / 92 | 7 | 0 | 92.4% |

待复核的真值位置如下。预测文件没有补入这些点。

- lim_d 的 No treatment control 在 x = 1、5 处与黑色实心点重叠。
- liu_c 的 AdCas9 在 x = 13、22 处与橙色点重叠。
- e24063_4 的 MA 在 x = 2、3，GGA 在 x = 3 处漏检。

核验模块 verification.verify 已读取七份预测和 85678a2 存档中的自动 staged 预测。hill_b 的纵轴 Spikes 被 CV 作为名称，单位为空，VLM 单位为 spikes。liu_c 的纵轴单位两路分别为 mm3 和 mm³。保留原始字段供核对。本表只统计 CV。

## 复现与限制

按 [CV 运行说明](../../README.md) 生成预测与叠加图。真值来自 85678a2 的 vlm_engine/benchmarks/automatic-seven/cases 中 after.point_details.expected，容差来自演示样例的已存标定。仅 hill_b 的文件哈希与基准记录一致，其余六张使用演示 JPG。这批图参与了调试，分数仅反映演示图上的表现。
