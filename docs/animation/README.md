# 多教师分组蒸馏分步图解

[项目首页](../../README.md) · [十段独立动画](../../README.md#stages) · [24 秒视频 · 1080p](method.mp4?raw=true) · [完整结构图](../grouped-distillation.svg) · [公式与实现](../grouped.md)

三个教师分别计算输入图像与 6 张参照图的相似度。学生网络用三个分支拟合教师提供的目标，每个分支输出 6 个分量。推理时，学生网络直接用分类头输出 MEL 分数。

## 01　特征提取与参照图对齐

<picture>
  <source media="(max-width: 700px)" srcset="frames/align-mobile.svg" />
  <img src="frames/align.svg" width="1120" alt="三行分别是三个教师的平均相似度向量，每一列都对应同一张参照图。正值用蓝色，负值用橙色。">
</picture>

ConvNeXt 与 PanDerm 的特征向量都含 768 个分量，但同一位置的分量可能描述不同的图像特征。选取同一组参照图后，三个模型的第 2 列就都表示输入图像与第 2 张参照图的相似程度。

每个教师先计算 6 个余弦相似度，减去这 6 个数的均值，再对所得向量做 L2 归一化。图中的数值是 12 张训练图像在各列的均值。蓝色表示正值，橙色表示负值，颜色越深，绝对值越大。左侧的图像为示意图。

## 02　教师分组

<picture>
  <source media="(max-width: 700px)" srcset="frames/group-mobile.svg" />
  <img src="frames/group.svg" width="1120" alt="三个教师同时向两组分配权重。第 1 组以两个卷积模型为主，PanDerm 占第 2 组权重的 75%。">
</picture>

色带宽度表示各教师分配给两组的比例，条形长度表示组内归一化后的权重。例如，ConvNeXt-Small 分给第 1 组的系数为 0.9。该组的三个系数之和为 1.8，因此它在第 1 组均值中的权重为 50%。

## 03　分支蒸馏

<picture>
  <source media="(max-width: 700px)" srcset="frames/fit-mobile.svg" />
  <img src="frames/fit.svg" width="1120" alt="共享分支拟合总体平均相似度，两个分组分支分别拟合各自高于总体平均值的部分。每个分支有六个分量。">
</picture>

共享目标取三个教师的平均值。两个分组目标分别用组内均值减去总体均值，再逐项将负值置零。在当前分配系数下，对同一张输入图像和同一个参照位置，至多有一组的目标为正。

第 2 列的两根柱子都高于零，均值分别约为 0.103 和 0.065。这两个正值来自不同的输入图像。计算时先逐图取正偏差，再对 12 张图像求平均。[仿体单图算例](../grouped.md)演示同一输入在第 2 列如何只保留第 2 组的正值。

动画底部的数字来自两轮训练记录。每轮更新三次，显示的是这一轮中共享项、分组项和正交项各自乘以损失权重后的均值。静态图保留第 2 轮的结果。

## 04　学生模型独立推理

<picture>
  <source media="(max-width: 700px)" srcset="frames/infer-mobile.svg" />
  <img src="frames/infer.svg" width="1120" alt="MobileNetV3-Large 的特征图从 112 × 112 逐级缩小至 7 × 7。全局池化产生 960 维特征，二分类头输出 MEL 分数。">
</picture>

导出时移除蒸馏投影层。学生网络将 960 维池化特征直接送入二分类头，MEL 分数取 softmax 的第二列。

图中的五个尺度对应 [MobileNetV3-Large](../../derm/models.py) 特征提取器中索引为 1、3、6、12 和 16 的模块。下排将每层特征图划成 7 × 7 个区域，在每个区域内对 12 张图像、全部通道和区域内各像素的响应求均方根。每层以自身最大值为 100，暖色表示该层中响应较强的位置。由于各层单独归一化，颜色只适合在同一层内比较。

[工作站仿真](../application/README.md)使用同一个学生模型，五幅响应图只统计一张硅胶仿体图像。

## 数据与构建

| 内容 | 输入 | 对应实现 |
| --- | --- | --- |
| 分组权重与训练配置 | [三教师训练记录](../../results/grouped_training.json) | [routing](../../derm/grouped.py) |
| 相似度矩阵与三个监督目标 | [样本均值](../../results/grouped_profile_means.json) | [profile、decompose](../../derm/grouped.py) |
| 五层学生特征响应 | [各区域的相对均方根](../../results/student_spatial_rms.json) | [特征统计](responses.py) |
| 双教师消融差值图 | [评估统计与置信区间](../../results/ablation.json) | [配对评估](../../derm/evaluate.py) |

相似度统计沿用原型的教师权重和参照图顺序，关闭随机增强。统计样本含参照图本身，仅用于展示计算过程。双教师消融实验在独立的图表中呈现，各行按后一组减前一组计算，置信区间按患者配对重采样。

动画和差值图用 [XeLaTeX 与 TikZ](story.tex) 排版。[构建脚本](render.py)通过 PyMuPDF 提取各层的矢量路径，用 lxml 合并图层并嵌入 [CSS 时间轴](timeline.css)。动画每幕 6 秒，共 24 秒。系统请求减少动态效果时，首页保留第一幕。

在仓库根目录执行以下命令即可从汇总数据重建图形，无需读取图像和模型权重。

```bash
python -m pip install PyMuPDF lxml
python docs/animation/render.py
```

构建需要 Python 3.11 或更高版本、XeLaTeX、standalone、TikZ、pgfplots、xeCJK、Times New Roman 和微软雅黑。中间文件位于 `.work/animation/`。生成的 SVG 将文字转换为矢量轮廓，浏览器无需安装这些字体。

1080p 视频由 [录制程序](record.cjs)按每秒 30 帧从宽屏 SVG 生成。运行环境需要 Node.js、Playwright、Chromium 和 FFmpeg。将环境变量 `CHROMIUM_PATH` 和 `FFMPEG_PATH` 分别设为两个可执行文件的路径后，在仓库根目录执行以下命令。

```bash
node docs/animation/record.cjs .work/animation/method.mp4
```
