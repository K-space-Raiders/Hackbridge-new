# CV 与几何重建

负责人：石全涛

存放坐标轴与图例 OCR、曲线提取、像素到数据坐标转换的代码。

# Graph2Sci CV-Only Chart Data Extractor (`cv_path`)

负责 Graph2Sci 项目中**不依赖大模型的 CV 数值提取路径**（石全涛分支）。

## 核心功能
1. **OCR 识别 (`ocr_engine.py`)**：自动识别坐标轴刻度值、轴标签、图表标题与图例文本（macOS 上默认调用原生 Vision 框架，Linux/服务器端可无缝切换 PaddleOCR / Tesseract / EasyOCR）。
2. **坐标轴检测与标定 (`axis_calibrator.py`)**：通过暗像素投影定位绘图区边框 (`plot_area`)，基于 RANSAC 鲁棒线性回归建立像素坐标 `(x_px, y_px)` 到真实数值 `(x_val, y_val)` 的线性映射并输出 $R^2$ 置信度。
3. **曲线分割与数据点提取 (`curve_segmenter.py`)**：自动提取图例色块并屏蔽图例区域，按颜色分割多条曲线、区分实线/虚线 (`solid` / `dashed`)、定位数据标记点 (`marker`) 中心并映射为结构化数值。
4. **统一 JSON 接口与重投影验证 (`pipeline.py`)**：输出标准 JSON（含 `x_val, y_val, x_px, y_px`），并支持将恢复的数据点重投影回原图生成对比图。

## 快速运行
```bash
# 运行测试与精度评测（生成 3 张样例图、JSON 结果和重投影验证图）
/opt/anaconda3/envs/QUANTAO_SHI_25339060/bin/python3 test_and_eval.py

# 对单张图表提取数据
/opt/anaconda3/envs/QUANTAO_SHI_25339060/bin/python3 pipeline.py samples/chart_01_paper_ab.png --out out.json --vis overlay.png
```

## 七图复测

在仓库根目录使用已安装依赖的 macOS Python 环境运行。图像来自演示分支 867d909。脚本只读取索引中的 ID 和图像，不需要模型预测或真值文件。

```bash
mkdir -p /tmp/graph2sci-demo
git archive 867d909 app/hill_b | tar -x -C /tmp/graph2sci-demo
python cv_engine/run_seven.py /tmp/graph2sci-demo/app/hill_b cv-seven
python cv_engine/pipeline.py app/hill_b/chart.png --markers --out hill_b.json
(cd cv_engine && python -m unittest test_calibration)
```

批量结果保存在 `predictions/<id>.json` 和 `overlays/<id>.png`。图像路径相对演示目录。绿色为绘图区，黄色圆圈为预测位置。复测使用 macOS Vision，其他 OCR 后端的分词和识别率可能不同。

`--markers` 启用实验性离散标记检测，适用于上部或右侧有英文图例的线性折线图。它根据图例色相、灰度和空心区域区分曲线，不按横轴刻度补点。线型和置信度尚未估计，分别输出 `unknown` 和 `null`。重叠标记、相近颜色和误差线可能造成漏检或误检。原有分割方式仍为单图默认选项。

## Linux 与新版评测

Ubuntu 安装 Tesseract 英文模型后可直接使用命令行后端。以下命令从仓库根目录运行。Python 依赖建议安装在虚拟环境内。

```bash
sudo apt-get install tesseract-ocr tesseract-ocr-eng
python -m pip install -r cv_engine/requirements.txt
python cv_engine/pipeline.py app/hill_b/chart.png --ocr tesseract --markers --out hill_b.json
```

七图批处理也支持 `--ocr tesseract`。明确指定后端可避免本地已有 PaddleOCR 或 EasyOCR 影响选择。Vision 仅适用于 macOS。见[新版预测与复现实验](benchmarks/portable/README.md)。原 `benchmarks/seven` 保留 #10 的结果，供 #11 使用同一批数据复现核验。
