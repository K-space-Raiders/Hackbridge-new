# 数据集构建

负责人：陈鸿睿

存放合成折线图、生成真值标签和准备测试集的脚本。

## 当前生成器

generate.py 以固定随机种子生成 train、validation、test 样本。每个样本目录包含 chart.png 与 expected.json，数据集根目录包含 manifest.jsonl 和 dataset.json。真值与 VLM 现有接口兼容，点级真值额外记录原图像素坐标，困难类型写入 conditions。

覆盖五类条件：清晰图、JPEG 压缩、局部遮挡、曲线交叉，以及交叉加压缩和遮挡。交叉通过错相周期曲线生成；遮挡框在绘图区内随机采样；压缩在绘图完成后经过可控质量的 JPEG 编码，再保存成 PNG。每个样本的数值、样式、压缩质量和遮挡框均可从种子复现。

在仓库根目录运行：

```sh
python -m pip install -r datasets/requirements.txt
python -m datasets.generate datasets/generated --count 60 --seed 42
```

可用重复的 --condition 选择一组子集，例如只生成交叉与遮挡：

```sh
python -m datasets.generate datasets/hard-cases --count 30 --seed 7 \
  --condition crossing --condition occlusion
```

统一图表 JSON 记录见 chart.schema.json。CV 结果可继续附带 axes、plot_area、confidence 等诊断字段；VLM 可省略像素坐标。公共字段沿用 VLM 已落地的 chart_type、x_axis、y_axis、series[].name 与 series[].points[].x/y。

当前数据来自合成图表。报告应分别给出各难例分组的结果，不能将合成测试分数当作真实论文图表的泛化证据。
