# 多教师分组蒸馏分步图解

[返回项目首页播放动画](../../README.md) · [完整结构图](../grouped-distillation.svg) · [公式与实现](../grouped.md)

四幅图对应同一个三教师原型。它使用 6 张参照图，学生的训练投影层输出 18 个分量。下文的相似度与监督目标均为 12 张训练图像的汇总值。

## 01　教师分组

<picture>
  <source media="(max-width: 700px)" srcset="distillation-mobile.svg#scene-group" />
  <img src="distillation.svg#scene-group" width="1080" alt="三个教师同时向两组分配权重。第一组以两个卷积模型为主，PanDerm 占第二组权重的 75%。">
</picture>

色带宽度表示各教师分配给两组的比例，条形长度表示组内归一化后的权重。例如，ConvNeXt-Small 分给第 1 组的系数为 0.9。该组的三个系数之和为 1.8，因此它在第 1 组均值中的权重为 50%。

## 02　参照图对齐

<picture>
  <source media="(max-width: 700px)" srcset="distillation-mobile.svg#scene-align" />
  <img src="distillation.svg#scene-align" width="1080" alt="三行分别是三个教师的平均相似度向量。每列对应同一张参照图，绿色为正，橙色为负。">
</picture>

每个教师分别提取输入图像和 6 张参照图的特征。计算余弦相似度后，每张输入图像得到一个 6 维向量。先对这个向量做中心化和 L2 归一化，再沿样本维求平均。绿色和橙色分别表示正值和负值，颜色深浅表示绝对值大小。

## 03　分支蒸馏

<picture>
  <source media="(max-width: 700px)" srcset="distillation-mobile.svg#scene-fit" />
  <img src="distillation.svg#scene-fit" width="1080" alt="共享分支拟合总体平均相似度，两个分组分支分别拟合各自高于总体平均值的部分。每个分支有六个分量。">
</picture>

共享目标取三个教师的平均值。两个分组目标取各自的组内均值减去总体均值，再逐项将负值置零。对同一张输入图像和同一个参照位置，两组至多有一组的目标为正。

图中两组在同一列都可以有正值。例如，第 2 列的组均正偏差分别约为 0.103 和 0.065。两者来自不同输入图像。计算顺序是先逐图取正偏差，再求 12 张图像的平均值。

## 04　学生推理

<picture>
  <source media="(max-width: 700px)" srcset="distillation-mobile.svg#scene-infer" />
  <img src="distillation.svg#scene-infer" width="1080" alt="导出模型接收 224 × 224 的 RGB 图像，由 MobileNetV3-Large 提取特征，经全局池化和二分类头输出 MEL 分数。">
</picture>

导出时移除蒸馏投影层。学生网络将 960 维池化特征直接送入二分类头，MEL 分数取 softmax 的第二列。图中的特征平面和连线示意计算顺序，实际网络定义见 [models.py](../../derm/models.py)。

## 数据与构建

| 内容 | 输入 | 对应实现 |
| --- | --- | --- |
| 分组权重与训练配置 | [三教师训练记录](../../results/grouped_training.json) | [routing](../../derm/grouped.py) |
| 相似度矩阵与三个监督目标 | [样本均值](../../results/grouped_profile_means.json) | [profile、decompose](../../derm/grouped.py) |
| 双教师消融差值图 | [评估统计与置信区间](../../results/ablation.json) | [配对评估](../../derm/evaluate.py) |

相似度统计沿用原型的教师权重和参照图顺序，关闭随机增强。统计样本含参照图本身，仅用于展示计算过程。双教师消融实验在独立的图表中呈现，各行按后一组减前一组计算，置信区间按患者配对重采样。

动画和差值图用 [XeLaTeX 与 TikZ](story.tex) 排版。[构建脚本](render.py)通过 PyMuPDF 提取各层的矢量路径，用 lxml 合并图层并嵌入 [CSS 时间轴](timeline.css)。动画每幕 6 秒，共 24 秒。系统请求减少动态效果时，首页保留第一幕。

在仓库根目录执行以下命令即可从汇总数据重建图形，无需读取图像和模型权重。

```bash
python -m pip install PyMuPDF lxml
python docs/animation/render.py
```

构建需要 Python 3.11 或更高版本、XeLaTeX、standalone、TikZ、pgfplots、xeCJK、TeX Gyre Termes X、宋体、微软雅黑和 Segoe UI。构建中间文件位于 `.work/animation/`。生成的 SVG 已将文字转换为矢量轮廓，浏览器无需安装这些字体。
