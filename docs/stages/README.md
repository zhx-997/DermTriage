# 分环节动画与复算

[返回项目首页](../../README.md) · [下载分章视频 · 1080p](dermtriage.mp4?raw=true) · [系统总图](system.svg) · [静态总图](stills/system.svg)

完整影片长 98 秒，包含系统总图、十个计算环节和一段三维工作站演示。首页的各段动画独立循环，影片按下面的时间顺序串联。播放器支持 MP4 章节时，可直接跳到指定环节。

## 影片时间轴

| 起始时间 | 环节 | 画面中可以核对的量 | 静态图 |
| --- | --- | --- | --- |
| 00:00 | [系统架构](system.svg) | 冻结教师、学生投影、联合损失与导出后的推理路径 | [总图](stills/system.svg) |
| 00:10 | [① 固定参照集](01-anchors.svg) | 12 张图像来自 10 个病灶，选取 6 个不同病灶 | [①](stills/01-anchors.svg) |
| 00:17.50 | [② 三教师编码](02-encoders.svg) | 每个 768 维向量按 32 维一段分成 24 段 | [②](stills/02-encoders.svg) |
| 00:21.25 | [③ 相似度对齐](03-alignment.svg) | 逐行比较余弦相似度和中心化、归一化后的结果 | [③](stills/03-alignment.svg) |
| 00:28.75 | [④ 教师软分组](04-weights.svg) | 先按教师分配权重，再按组归一化，最后逐列计算两个加权均值 | [④](stills/04-weights.svg) |
| 00:40 | [⑤ 共享与分组目标](05-targets.svg) | 两组的有符号偏差与截断后的正偏差 | [⑤](stills/05-targets.svg) |
| 00:47.50 | [⑥ 学生投影](06-projection.svg) | 三路投影的批均值、三种配对的平方余弦及加权正交项 | [⑥](stills/06-projection.svg) |
| 00:55 | [⑦ 参数更新](07-update.svg) | 每批的五项损失、总损失和裁剪前后的全局梯度范数 | [⑦](stills/07-update.svg) |
| 01:02.50 | [三维工作站](../application/README.md) | 探头下降、接触、镜内视野、屏幕输出与复位 | [全景](../application/workstation.jpg) |
| 01:20.50 | [⑧ 输入预处理](08-input.svg) | RGB 三通道像素直方图和标准化前后的均值 | [⑧](stills/08-input.svg) |
| 01:24.25 | [⑨ 学生独立推理](09-classifier.svg) | 五层空间响应、全局池化、两个类别的原始分数和 softmax 输出 | [⑨](stills/09-classifier.svg) |
| 01:33 | [⑩ 校准与评估](10-evaluation.svg) | 四组模型各自的阈值、检出数、误报数与 AUROC | [⑩](stills/10-evaluation.svg) |

## 画面和数据的对应关系

**①至⑤**　参照集取自三教师原型。①的图标按每个病灶的照片数排列，说明抽样单位。②至⑤以[硅胶仿体图](../application/phantom.png)为输入，用原型的三个冻结教师与同一套参照图计算，每行或每列的 `a1` 至 `a6` 始终对应相同的参照位置。⑤的两条向量由六个位置共同组成，图中平方余弦比较的是这两个向量。详见[分组公式和第 2 列的计算过程](../grouped.md)。

**⑥与⑦**　两段按相同的批次顺序回放。⑥中每格是四张图在同一投影分量上的平均值。正交项先对每张图的三个分支两两配对，再对有效配对的平方余弦取均值。对批均值直接求余弦会得到不同结果。⑦的柱长和数字已计入各项系数，折线依次连接六个批次的总损失。

| 更新 | 标签交叉熵 | 类别蒸馏 | 共享项 | 分组项 | 正交项 | 总损失 | 裁剪前梯度范数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.60844 | 3.71513 | 0.25409 | 0.03131 | 0.01197 | 4.62095 | 29.999 |
| 2 | 0.29195 | 1.70723 | 0.21952 | 0.01670 | 0.01848 | 2.25389 | 28.133 |
| 3 | 0.48878 | 2.21937 | 0.16444 | 0.02532 | 0.01425 | 2.91217 | 22.481 |
| 4 | 0.48439 | 2.58331 | 0.16521 | 0.02452 | 0.02694 | 3.28438 | 46.565 |
| 5 | 0.47447 | 1.78671 | 0.17926 | 0.02430 | 0.01010 | 2.47484 | 16.573 |
| 6 | 0.08961 | 0.71455 | 0.12746 | 0.01138 | 0.01711 | 0.96011 | 12.420 |

总损失按原始精度求和，表中各列单独四舍五入。六批的梯度范数均超过 5，裁剪后均为 5.000。用同一份训练清单、初始化、教师权重和随机种子重放后，病灶抽样顺序与存档一致。逐项比较导出模型的 312 个参数及缓冲张量，最大绝对差为 0。

**⑧与⑨**　两段使用同一张仿体图。⑧将缩放后的 224 × 224 图像按 16 × 16 像素分块显示。直方图各有 32 个等宽区间，柱高按本通道最大频数归一化。⑨的五个网格来自[单图特征记录](../application/phantom.json)，中心格显示该区域所有通道和像素的响应均方根相对于本层峰值的比例。分类头接收完整的 960 维池化向量。

**⑩**　数据来自单独开展的[双教师消融实验](../experiments.md)。69 个圆点表示校准集的 69 张 MEL 图像，着色的 63 个表示最低检出要求。评估集的检出和误报来自固定阈值下的[四组统计](../../results/ablation.json)，相邻组的变化量由[逐图配对计数](../../results/paired_flags.json)复算。

## 从存档复算

在仓库根目录使用 Python 3.11 或更高版本执行。`docs.stages.records` 只依赖 NumPy，可复算存档中的关键量。安装完整依赖后，后两条命令还会调用项目中的 PyTorch 分组实现。各项复算均无需下载训练照片或模型权重。

```bash
python -m pip install "numpy>=1.26"
python -m docs.stages.records
python -m pip install -r requirements.txt
python -m docs.animation.example
python -m unittest discover -s tests -v
```

[records.py](records.py) 核对[分环节数据](../../results/stage_trace.json)、[两轮训练记录](../../results/grouped_training.json)、[教师相似度向量](../animation/phantom_profiles.json)与学生模型输出。`mean_projection` 按分支和参照位置排列，`pairs` 依次对应共享与第 1 组、共享与第 2 组、第 1 组与第 2 组。每项保留有效配对数量和平方余弦之和。

## 重建动图和影片

宽屏与窄屏共用同一份数据和播放顺序。宽屏并列显示前后两步，窄屏上下排列。[plate.py](plate.py) 负责矢量绘制和计时，[teachers.py](teachers.py) 描述参照集与教师计算，[student.py](student.py) 描述投影、训练更新、推理和评估。⑤使用独立的 [TikZ 源文件](../animation/example.tex)。

先安装项目依赖和 [XeLaTeX 绘图环境](../animation/README.md)。字体目录需含微软雅黑、Segoe UI 及其粗体，默认读取 Windows 字体目录，也可用 `DERM_FONT_DIR` 指定。以下命令会覆盖对应的矢量图和章节清单。

```bash
python -m pip install svgwrite==1.4.3 fonttools lxml PyMuPDF
python -m docs.animation.illustrate
python -m docs.stages.build
```

[视频录制程序](record.cjs)按[章节清单](chapters.json)读取动画，在第七段后插入工作站原片，写入 12 个章节。需要 Node.js、Playwright、Chromium 和带 libx264 的 FFmpeg。将 `CHROMIUM_PATH` 和 `FFMPEG_PATH` 分别设为两个可执行文件的路径，选择尚不存在的输出文件名。

```bash
node docs/stages/record.cjs .work/dermtriage.mp4
```

## 用原始权重重放训练

该步骤依赖本地的 12 张训练图像、原始清单、三份教师权重、学生初始权重和训练后保存的学生模型。将[原型配置](../../results/grouped_training.json)的 `grouping` 对象单独保存为 `data/prototype.json`，其中参照图数为 6。默认训练配置的参照图数为 32。

```bash
python -m docs.stages.measure --manifest data/prototype.csv --config data/prototype.json --initial runs/init/model.pt --student runs/grouped/student.pt --teachers runs/small/model.pt runs/tiny/model.pt data/panderm_base.pth --out .work/stage_trace.json
```

[measure.py](measure.py) 先检查权重摘要，再用训练程序的初始化、采样和损失函数重放六次更新，按批统计投影与损失，最后逐项核对导出模型。真实训练数据仅保留批次和总体统计。图像标识、病灶编号、逐图预测及模型权重保存在本地。
