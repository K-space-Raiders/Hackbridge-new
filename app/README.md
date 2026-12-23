# 系统集成与演示

负责人：许嘉欣

存放模块集成、交互界面和端到端演示代码。

## Hill 5B 单图 Demo

在仓库根目录运行 `python3 -m http.server 8000 --bind 127.0.0.1`，然后打开 [本地 Demo](http://127.0.0.1:8000/app/hill_b/)。

点击原图上的标记、恢复曲线上的点或核验记录，查看 CV 和 VLM 的读数、偏差与待复核原因。虚线边框表示模型读数的反投影位置。恢复曲线绘制核验输出的 `series`，该样例只有一条曲线包含两路对齐点。

页面读取 [已有核验结果](../verification/examples/hill_b.json)。原图随仓库保存。从本地服务打开后即可演示。

原图裁自 Hill 等在 eLife（2019）发表的图 5B。 [论文](https://doi.org/10.7554/eLife.45545) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
