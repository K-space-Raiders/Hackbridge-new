# 跨平台 CV 与重叠标记复测

## 七张论文图

[新版预测](predictions/) 使用 macOS Vision。保留旧版目录供之前的双路核验复现。新版按曲线名称一对一匹配，同一真值点需同时满足横轴跨度 1% 和纵轴跨度 5% 的容差。

| 图 | #10 命中 | 新版 Vision 命中 | 真值 |
|---|---:|---:|---:|
| hill_b | 26 | 26 | 26 |
| lim_b | 12 | 12 | 12 |
| lim_d | 10 | 11 | 12 |
| liu_c | 8 | 9 | 10 |
| e24063_4 | 9 | 12 | 12 |
| e47188_6d | 10 | 10 | 10 |
| e47188_6e | 10 | 10 | 10 |
| 合计 | 85 | 90 | 92 |

[Ubuntu 24.04 实测](https://github.com/K-space-Raiders/Hackbridge-new/actions/runs/52259108475)、本机 Tesseract 5.5.3 与 Vision 均命中 90/92（97.8%），未匹配预测为 0。lim_d 的 No treatment control 在 x=1、liu_c 的 AdCas9 在 x=13 仍缺少足够可见轮廓。分数仅衡量同名系列上的点，轴标题和单位仍需核对，例如 Tesseract 可能误读 lim_d 的纵轴说明和 liu_c 的体积单位。

这七张图参与了调试。除 hill_b 外，演示 JPG 与自动 VLM 评测存档中的文件哈希不同。分数不能直接替换已有双路评测结果，需使用新版 JSON 重新核验。

## 固定种子的 50 张新合成图

从 #6 生成器的独立种子一次生成 50 张图，另用种子 171 的样例调试。所有拆分均用于评测，未用于训练。旧版为 33be4f9 的 Vision 标记模式。三组均在 macOS 上运行，所有失败样本保留在分母内。每格为命中数 / 未匹配预测数。[逐图记录](synthetic.csv) 中 error 非空表示提取失败。

| 条件 | 图数 | 真值 | 旧版 Vision | 新版 Vision | 新版 Tesseract |
|---|---:|---:|---:|---:|---:|
| 清晰 | 11 | 228 | 60 / 7 | 103 / 26 | 216 / 0 |
| 压缩 | 11 | 164 | 36 / 36 | 82 / 23 | 144 / 0 |
| 遮挡 | 10 | 213 | 38 / 29 | 101 / 41 | 198 / 0 |
| 交叉 | 9 | 190 | 59 / 11 | 111 / 24 | 156 / 0 |
| 交叉、压缩及遮挡 | 9 | 188 | 28 / 12 | 81 / 5 | 75 / 2 |
| 合计 | 50 | 983 | 221 / 95 | 478 / 119 | 789 / 2 |

优先在此类图上使用 Tesseract。它覆盖 80.3% 的真值点，混合难例仅命中 75/188。新版 Vision 的覆盖率从 22.5% 提升至 48.6%，未匹配预测也有所增加。两版 Vision 各有一张遮挡图标定失败。合成图共用绘图模板、英文系列名和坐标范围，结果不能外推到不同论文版式。

## 复现

在仓库根目录运行。以下命令从团队分支提取固定版本的图像、评分数据和生成器。需要已获取相关远端分支。Linux 使用 Tesseract，macOS 上可将其替换为 vision。图像生成环境为 Python 3.14、Matplotlib 3.11.2、NumPy 2.5.4 和 Pillow 13.0.0，渲染和 OCR 版本可能影响结果。

```bash
export PYTHONPATH=.
work=$(mktemp -d)
git archive 867d909 app/hill_b | tar -x -C "$work"
git archive 85678a2 vlm_engine/benchmarks | tar -x -C "$work"
git archive 9f7e7ae datasets | tar -x -C "$work"
python cv_engine/run_seven.py "$work/app/hill_b" "$work/result" --ocr tesseract
python cv_engine/score_seven.py "$work/app/hill_b" "$work/vlm_engine/benchmarks/automatic-seven" "$work/result"
python "$work/datasets/generate.py" "$work/new50" --count 50 --seed 25339060
python cv_engine/eval_generated.py "$work/new50" "$work/synthetic.json" --ocr tesseract
```

复算旧版时，将 33be4f9 的 cv_engine 解压到独立目录，把本版 eval_generated.py 复制到旧版 cv_engine 中，并从当前仓库根目录运行该脚本，指定 `--ocr vision`。Ubuntu 工作流会上传包含七份 JSON、叠加图和 scores.json 的 linux-seven 构件，保留 14 天。
