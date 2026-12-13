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
