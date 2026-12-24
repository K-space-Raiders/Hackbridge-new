# 七张论文折线图的自动读图复测

模型为本地 Qwen2.5-VL-3B-Instruct MLX 4-bit，使用原图尺寸、确定性生成和每次读点最多 1024 token。基线是仓库已有的 `markers`，候选是 `staged`。候选先从原图读轴标签、刻度和按图例符号归组的文字，再按可见标记独立估计坐标。候选输出无效或缺少任何完整坐标时，尝试用 `markers` 恢复输出。

两次推理只使用原图。图例真值、作者数据和评分轴跨度始终只用于评测。同名曲线按横坐标误差从小到大一对一配对，横轴允许 1% 轴跨度、纵轴允许 5% 轴跨度。全部 92 个真值点计入分母。纵轴字段严格匹配要求名称、单位和刻度类型全部一致。

## 结果

| 指标 | 原 `markers` | 实验 `staged` |
| --- | ---: | ---: |
| 可评分图 | 6/7 | 7/7 |
| 坐标落在容差内 | 16/92 | 15/92 |
| 未匹配预测 | 70 | 70 |
| 全图没有真值标记的横轴刻度附近预测 | 16 | 16 |
| 图例名称集合完全匹配 | 5/7 | 5/7 |
| 纵轴字段完全匹配 | 3/7 | 6/7 |
| 可评分输出中的空纵坐标点 | 21 | 21 |

横轴刻度指标统计预测 x 在评分容差内靠近已标出的横轴刻度、但距图中所有真值 x 都超过该容差的点。它只是刻度误检的代理指标。

- `e24063_4` 的模型回复把单个图表对象放进数组。实验模式只解包长度为 1 的数组，恢复了一个容差内读数。该图仍漏掉另外 11 个点。
- `hill_b` 的 `Gfap Smo CKO` 仍被拆成两条。不能只凭文本把两条预测合并，因为缺少同一图例符号的独立证据。
- `lim_b` 仍有 21 个空纵坐标。纵轴文本字段的恢复和逐点纵坐标的恢复是两项不同指标。
- `e47188_6d` 从 7 个容差内点降到 5 个。实验模式保留为显式选项，用于继续对照。

## 复现

解压团队之前的 `graph2sci-cv-vlm-comparison.zip`，设置 `BENCHMARK` 为解压目录、`MODEL` 为本地模型目录，从仓库根目录执行。两个输出目录必须是新目录。单图解析失败会记录在报告并使评测命令返回非零。

```sh
python -m vlm_engine.evaluate "$BENCHMARK/samples" ./before \
  --model "$MODEL" --prompt-style markers \
  --scoring-calibrations "$BENCHMARK/calibrations" --point-details
python -m vlm_engine.evaluate "$BENCHMARK/samples" ./after \
  --model "$MODEL" --prompt-style staged \
  --scoring-calibrations "$BENCHMARK/calibrations" --point-details
```

[summary.json](summary.json) 提供逐图指标以及图片、真值和评分文件的 SHA-256。[cases](cases/) 保留前后模型回复、结构化预测和逐点评分。本次两组均运行 7 图推理。最终解析器更新后，对 6 张图用保存的模型回复重新解析，并对格式失败的 `e24063_4` 重新推理，其余样本的点预测与推理时保存的结果一致。论文和图像授权见原评测包的 `SOURCES.txt`。
