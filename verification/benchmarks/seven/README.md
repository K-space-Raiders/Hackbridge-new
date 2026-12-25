# 七张论文图的双路逐点核验

[自动组](automatic/) 和 [人工辅助组](assisted/) 每组各 7 份标准图表 JSON。[汇总](summary.json) 提供逐图输入数、对齐数、待复核数和原因计数。评测读取 `series`，界面读取 `aligned_points`、`disputed_points`。两组分别使用同一批 85 个 CV 点。

| 样本 | CV 点 | 自动 VLM 点 | 自动对齐 | 自动待复核 | 辅助 VLM 点 | 辅助对齐 | 辅助待复核 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hill_b | 26 | 18 | 0 | 38 | 25 | 25 | 1 |
| lim_b | 12 | 21 | 0 | 21 | 12 | 12 | 0 |
| lim_d | 10 | 21 | 3 | 18 | 12 | 10 | 2 |
| liu_c | 8 | 16 | 0 | 24 | 8 | 8 | 0 |
| e24063_4 | 9 | 1 | 1 | 8 | 8 | 8 | 1 |
| e47188_6d | 10 | 16 | 5 | 11 | 10 | 10 | 0 |
| e47188_6e | 10 | 16 | 4 | 12 | 10 | 10 | 0 |
| 合计 | 85 | 109 | 13 | 132 | 85 | 83 | 4 |

每对对齐点保留 CV 坐标。待复核按记录计数，可能包含单路点或一对有分歧的读数。两路都遗漏的位置不会出现在核验记录中。对照 92 个真值点，自动组命中 13 个（14.1%），人工辅助组命中 83 个（90.2%），两组已接受点均在容差内。仅按两路一致性筛选会牺牲覆盖率，本批单跑 CV 命中 85 个。

- 自动组的 `hill_b` 拆开了图例，WT 的 6 对读数纵坐标超差。`lim_b` 的 21 个 VLM 点都缺纵坐标。`liu_c` 的 `mm3` 和 `mm³` 已按相同单位处理，但自动组两路横坐标仍未配对。
- 人工辅助组的 `hill_b`（WT，x ≈ 48.64）和 `e24063_4`（MA，x ≈ 1.00）各有一个 CV 单路点。`lim_d` 的 No treatment control 在 x ≈ 1、5 各有一个 VLM 单路点。

## 输入与评测口径

- CV 取自 [#10](https://github.com/K-space-Raiders/Hackbridge-new/pull/10) 的 macOS Vision 预测。按样本 ID 和文件名配对，核对 CV 的图片路径和尺寸。只有 `hill_b` 与自动 VLM 存档中的图片哈希一致，另外六张 CV 使用演示 JPG。结果仅代表这批演示样本。
- 自动组取 [#9](https://github.com/K-space-Raiders/Hackbridge-new/pull/9) 的 `after.prediction`（staged）。人工辅助组从 [#8](https://github.com/K-space-Raiders/Hackbridge-new/pull/8) 的 `runs.assisted.report` 取出全部 VLM 读数，按原曲线和点索引复原，使用新版 CV 重新投影。这里的 85 个辅助读数与 #6 早期 guided 表中的 95 个读数属于不同输入。两组都复用存档，无需再次调用模型。
- 使用演示轴范围的横向 1%、纵向 5% 作为容差。核验不使用真值。生成报告后，单独取 #9 的 `after.point_details.expected` 作真值，使用项目评分器和 [#6](https://github.com/K-space-Raiders/Hackbridge-new/pull/6) 的同名曲线评测复算。两组逐图命中数一致。

## 复现

在含本模块的仓库根目录执行。各输入分支尚未合并时，可用 Git 快照在临时目录中组合，不需要切换分支。

```sh
git fetch origin refs/pull/8/head refs/pull/9/head refs/pull/10/head
inputs=$(mktemp -d)
git archive 867d909103467f11463246d8530c846d9446fbfc app/hill_b | tar -x -C "$inputs"
git archive 85678a283f4747fe14cd7af38c6ec072a1411922 vlm_engine/benchmarks/automatic-seven/cases | tar -x -C "$inputs"
git archive 33be4f9f8de6dbd48a1e055fd86e539b1f073679 cv_engine/benchmarks/seven/predictions | tar -x -C "$inputs"
python3 -m verification.run_seven --inputs "$inputs" --output "$inputs/reports" --demo-output "$inputs/demo-json"
python3 -m unittest verification.test_align verification.test_run_seven
```

`--demo-output` 可省略。指定一个新目录时会额外生成索引和 7 份含两种模式及路径状态的样本 JSON。可用这些文件替换演示副本中 `app/hill_b/samples/` 的同名 JSON，保留图片。页面中写死的“CV · 内置 OCR”应同步改成“CV · macOS Vision”。自动组的三张零对齐图返回空 `series`，仍可检查待复核记录。

已接入 #6 的评测命令可追加以下两个参数。不要把两组的父目录作为同一种方法读取。

```sh
--predictions verified_auto=verification/benchmarks/seven/automatic \
--predictions verified_assisted=verification/benchmarks/seven/assisted
```
