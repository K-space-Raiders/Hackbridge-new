# Graph2Sci

科研图表到可验证科学证据的原型项目。当前支持二维线性折线图的 CV 提取、视觉语言模型基线、合成数据生成与跨路径评测。

## 模块

- cv_engine/：OCR、坐标标定、曲线分割和像素坐标重建。
- vlm_engine/：结构化多模态模型基线与批量推理。
- datasets/：统一 JSON Schema、可复现的合成折线图和真值标签。
- evaluation/：CV、VLM、融合与消融结果的统一 benchmark。
- verification/：跨路径结果核验与纠错。
- science/：科研结论验证。
- app/：端到端 Demo。

公共图表记录沿用 chart_type、x_axis、y_axis、series[].name 和 series[].points[].x/y。CV 可补充 x_px/y_px 与标定诊断；扩展字段不会改变 VLM 的基础接口。完整字段定义见 datasets/chart.schema.json。

生成数据并运行跨路径评测：

```sh
python -m pip install -r datasets/requirements.txt
python -m datasets.generate datasets/generated --count 60 --seed 42
python -m evaluation.benchmark \
  --samples datasets/generated/test \
  --predictions cv=outputs/cv \
  --predictions vlm=outputs/vlm \
  --predictions fused=outputs/fused \
  --output outputs/benchmark.json
```
