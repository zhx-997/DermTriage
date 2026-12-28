# 基于多教师分组蒸馏的黑色素瘤图像分类

DermTriage 用三个教师模型训练轻量级皮肤镜图像分类器。训练时，学生网络通过一个共享分支学习三个教师的平均响应，通过两个分组分支分别学习各组高于总体均值的部分。推理时只运行 MobileNetV3-Large，输出单张图像的黑色素瘤（MEL）分数。

[工作站仿真](docs/application/README.md) · [算法分步图解](docs/animation/README.md) · [分组实现](derm/grouped.py) · [训练与推理](docs/run.md) · [实验结果](docs/experiments.md)

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/application/workstation.jpg" />
  <source media="(max-width: 700px)" srcset="docs/application/workstation-mobile.webp" />
  <img src="docs/application/workstation.webp" width="960" alt="皮肤镜工作站三维仿真。探头下降至硅胶仿体表面，镜内视野放大色斑，屏幕依次显示五层特征响应和未校准的 MEL 分数 0.0378。">
</picture>

**皮肤镜采集与推理演示**　[18 秒视频 · 1080p](docs/application/workstation.mp4?raw=true) · [高清静帧](docs/application/workstation.jpg) · [仿体输入与模型输出](docs/application/README.md)

工作站、探头和硅胶仿体均为三维仿真。学生模型对这张[仿体图像](docs/application/phantom.png)做了一次前向计算，屏幕依次显示五层特征的响应分布和 MEL 分数 0.0378。该分数未经临床校准。

## 1. 分组蒸馏架构

项目源于第八届全球校园人工智能算法精英大赛 AI + 医学赛道。我负责轻量级学生网络的结构设计，将 [OrthKD（IJCAI 2026）](https://ijcai.org/proceedings/2026/774) 的双教师蒸馏方法用于皮肤镜图像分类，并在此基础上设计了多教师分组蒸馏方案。比赛提交版本采用单个卷积神经网络。双教师对照实验在备赛期间完成，三教师分组原型在赛后实现。

OrthKD 为两个教师各设置一个学生投影，并在两个投影之间施加正交约束。[原论文第 6.6 节](https://arxiv.org/html/2607.25545v1#S6.SS6)将多教师扩展列为后续研究方向。若直接扩展至 10 个教师并对所有投影两两施加约束，需要计算 45 对向量的余弦相似度。

分组方案将投影数量与组数关联。固定为两组时，学生端始终保留三个训练分支，最多计算三对正交约束。教师端仍需对每个模型分别执行前向计算。

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/animation/frames/align-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/animation/frames/align.svg" />
  <source media="(max-width: 700px)" srcset="docs/animation/distillation-mobile.svg" />
  <img src="docs/animation/distillation.svg" width="1120" alt="三教师分组蒸馏的四个阶段。三个教师用六张参照图对齐特征，按权重分成两组，监督一个共享分支和两个分组分支。导出的学生网络独立推理。">
</picture>

**三教师分组蒸馏**　[24 秒视频 · 1080p](docs/animation/method.mp4?raw=true) · [四幅分步图解](docs/animation/README.md) · [完整结构图](docs/grouped-distillation.svg)

动画中的相似度、分支目标和学生特征响应取自 12 张训练图像的汇总结果。第三幕按训练轮次显示共享、分组和正交三项损失的加权均值。

<details>
<summary>展开网络结构图和张量维度</summary>

![多教师分组蒸馏结构。三个教师生成共享目标和两个分组目标，学生从 960 维特征生成三路投影。推理时只保留 MobileNetV3-Large 和二分类头。](docs/grouped-distillation.svg)

图 1　采用 6 张参照图时的特征蒸馏与推理路径。红色虚线表示教师目标对学生分支的监督。分类损失与正交损失单独计算。[LaTeX 源文件](docs/grouped-distillation.tex)

</details>

### 1.1 教师特征与参照图

不同网络的特征向量即使维数相同，对应位置也未必表示相同的图像特征。为使教师输出可以逐项比较，训练开始前先从不同病灶各选一张图像，组成固定的参照集。每个教师分别提取并缓存参照图特征。

对输入图像 $x$，教师 $i$ 计算其特征与每张参照图特征的余弦相似度。将所得向量减去自身均值，再做 L2 归一化，得到 $z_i$。各教师的第 $j$ 个分量都对应同一张参照图 $a_j$。

### 1.2 分组权重与监督目标

原型采用 ConvNeXt-Small、ConvNeXt-Tiny 和 [PanDerm Base](https://github.com/SiyuanYan1/PanDerm) 作为教师。三个模型在总体均值 $c$ 中各占三分之一。分配系数 $q_{ik}$ 表示教师 $i$ 分配给第 $k$ 组的权重比例。每个教师的分配系数之和为 1，计算组内均值时再按列归一化。

| 教师 | 第 1 组分配系数 | 第 2 组分配系数 | 第 1 组归一化权重 | 第 2 组归一化权重 |
| --- | ---: | ---: | ---: | ---: |
| ConvNeXt-Small | 0.9 | 0.1 | 50.00% | 8.33% |
| ConvNeXt-Tiny | 0.8 | 0.2 | 44.44% | 16.67% |
| PanDerm Base | 0.1 | 0.9 | 5.56% | 75.00% |

第 1 组的分配系数之和为 1.8，因此 ConvNeXt-Small 在组内的实际权重为 $0.9/1.8=0.5$。按表中顺序将三个教师的相似度向量记为 $z_1,z_2,z_3$，两组的加权均值分别为

$$
m_1 = (9z_1 + 8z_2 + z_3)/18,\qquad
m_2 = (z_1 + 2z_2 + 9z_3)/12.
$$

共享分支拟合总体均值 $c=(z_1+z_2+z_3)/3$。第 $k$ 个分组分支拟合 $p_k=\max(m_k-c,0)$，按分量保留高于总体均值的部分。

在当前权重下，两组偏差满足 $m_2-c=-1.5(m_1-c)$。直接拟合带符号的差值时，两个非零目标方向相反，余弦相似度的平方达到最大值 1。将负差值置零后，两个分组目标的内积为零。

[分组计算与损失函数](docs/grouped.md) · [GroupedHeads 实现](derm/grouped.py) · [教师配置](configs/grouped.json)

### 1.3 学生投影与模型导出

学生分类头接收 960 维特征。训练时从同一特征引出一个线性层，将输出拆分成三个等长向量。每个向量的长度等于参照图数量 $A$。计入偏置后，投影层包含 $(960+1)\times 3A$ 个可训练参数。

| 配置 | 参照图数量 | 线性层输入与输出 | 单张图像的投影形状 | 训练时新增参数 |
| --- | ---: | --- | --- | ---: |
| 原型验证 | 6 | 960 → 18 | 3 × 6 | 17,298 |
| 仓库默认配置 | 32 | 960 → 96 | 3 × 32 | 92,256 |

蒸馏阶段冻结三个教师，仅更新学生网络和训练投影层。[训练目标](derm/losses.py)由五项损失加权组成。

$$
L = 0.2L_{\mathrm{CE}}+0.4L_{\mathrm{KD}}+0.2L_{\mathrm{shared}}
    +0.1L_{\mathrm{group}}+0.1L_{\mathrm{orth}}.
$$

分类项包括真实标签的交叉熵和 ConvNeXt-Small 的类别分布蒸馏损失。蒸馏温度为 3，KL 散度乘以温度的平方。共享项取 $u_0$ 与 $c$ 的平方欧氏距离。分组项分别计算 $u_1$ 和 $u_2$ 与各自目标的平方欧氏距离，再取两者的平均值。

仅当两个分支的目标向量范数均大于 $10^{-5}$ 时，该对输出才参与正交损失计算。正交项取整批有效配对的平方余弦均值。若无有效配对，该项为零。

[训练程序](derm/train.py)导出的 `student.pt` 只包含学生参数和实验组名。[推理程序](derm/predict.py)将输入转换为 224 × 224 的 RGB 图像，按 ImageNet 均值和标准差归一化，输出 softmax 的第 2 列 `mel_score`。推理无需教师权重、参照图或蒸馏投影层。

## 2. 三教师原型验证

原型从 HAM10000 训练集中选取 10 个病灶的 12 张图像，其中 6 张作为固定参照图。PanDerm 使用基础预训练权重。训练采用 CPU 和单精度浮点计算，随机种子为 42。按每批 4 张、每轮 3 批训练 2 轮，共完成 [6 次参数更新](results/grouped_training.json)。

对这 12 张图像关闭随机增强并执行前向计算，每个教师输出的特征张量形状为 `[12, 768]`。分组目标的形状为 `[12, 3, 6]`，三个维度依次表示图像、分支和参照图。以相同的归一化相似度向量为输入，用第 1.2 节的公式以双精度复算分组目标，与 PyTorch 单精度实现的最大绝对差为 $1.36\times10^{-7}$。

导出的学生模型含 4,204,594 个参数，可独立加载。12 张图像对应的分类输出形状为 `[12, 2]`。三教师原型已完成分组计算、训练和模型导出的功能验证，尚未进行独立的分类性能评估。

## 3. 双教师消融实验

四组实验使用同一份 MobileNetV3-Large 初始权重和相同的病灶抽样顺序，各更新 960 次。评估集含 206 名患者的 3,091 张图像，其中 53 张为 MEL。每个模型的分类阈值在另一批患者的图像上确定。

<picture>
  <source media="(max-width: 700px)" srcset="docs/animation/effects-mobile.svg" />
  <img src="docs/animation/effects.svg" width="1080" alt="相邻组的 AUROC 差值依次为 +0.0143、−0.0150 和 +0.0035，三个 95% 置信区间均包含零。检出数分别变化 +2、−2、0 张，误报数分别变化 +132、−170 和 −6 张。">
</picture>

*圆点表示后一组减前一组的 AUROC 差值，横线表示按患者配对重采样得到的 95% 置信区间。检出和误报的变化均按图像张数计算。*

<details>
<summary>展开训练集构成、教师配置和阈值选择方法</summary>

M2 和 M3 使用 ConvNeXt-Small 与经过任务微调的 PanDerm 作为教师。学生通过两个独立的线性层将 960 维特征分别投影到 768 维，拟合对应教师的特征。ConvNeXt-Small 另提供分类分数，PanDerm 只提供特征。

训练集包含 HAM10000 与 BCN20000 的 16,751 张图像，对应 8,162 个病灶，其中 857 个为 MEL。为避免重复拍摄的病灶因图像数量较多而被频繁采样，训练时先按来源和类别对病灶加权抽样，再从选定病灶随机抽取一张图像。

ISIC 2020 开发集按患者划分为校准集和评估集。校准集包含 3,550 张图像，其中 69 张为 MEL。每个模型分别选取至少检出 63 张 MEL 的最高阈值，对应校准集检出率不低于 90%。随后固定阈值，在评估集上统计检出和误报。由于 MEL 占比低，即使将评估图像全部判为非 MEL，准确率仍达 98.29%。

</details>

| 组别 | 训练目标（逐组累加） | AUROC | 平均精度 AP | 检出 MEL（张） | 误报（张） |
| --- | --- | ---: | ---: | ---: | ---: |
| M0 | 真实标签交叉熵 | 0.7047 | 0.1063 | 47 | 2,237 |
| M1 | 增加 ConvNeXt 分类蒸馏 | 0.7189 | 0.1292 | 49 | 2,369 |
| M2 | 增加两位教师的特征监督 | 0.7040 | 0.1329 | 47 | 2,199 |
| M3 | 增加两路投影的正交约束 | 0.7075 | 0.1283 | 47 | 2,193 |

[逐图配对统计](results/paired_flags.json)显示，M1 相较 M0 新检出 3 张 MEL，同时新增 1 张漏检，净增 2 张检出和 132 张误报。M2 同时引入两路特征监督，无法据此单独估计 PanDerm 特征的贡献。

M2 和 M3 检出了相同的 47 张 MEL。加入正交约束后，70 张非 MEL 图像不再误报，新增误报 64 张。M3 相对 M2 的 AUROC 差为 +0.0035，[按患者配对重采样](derm/evaluate.py) 2,000 次得到的 95% 置信区间为 [−0.0173, +0.0243]。区间包含零，本次实验未观察到稳定的排序性能增益。

[实验数据与权重校验值](results/ablation.json) · [实验设计及 ISIC 2019 阈值迁移结果](docs/experiments.md)

## 4. 运行与验证

使用 Python 3.11 或更高版本，在仓库根目录安装依赖并执行测试。测试覆盖分组计算、学生参数量、实验计数、特征统计和仿体输入，无需另行下载数据集或模型权重。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

按[运行说明](docs/run.md)准备本地图像清单、学生初始权重和教师权重。以下命令使用 CUDA 训练分组模型，使用 CPU 执行单图推理。默认配置需要至少 32 个不同的训练病灶。教师权重顺序与 `configs/grouped.json` 一致，输出目录由程序新建。

```bash
python -m derm.train --arm grouped --manifest data/train.csv --student runs/init/model.pt --teachers runs/small/model.pt runs/tiny/model.pt data/panderm_base.pth --config configs/grouped.json --out runs/grouped --device cuda
python -m derm.predict runs/grouped/student.pt data/image.jpg
```

复用第 2 节的小规模配置时，将配置副本中的 `anchors` 设为 `6`，通过 `--config` 指定该副本，并将训练命令中的 `--device cuda` 替换为 `--device cpu --batch 4 --steps 3 --epochs 2 --workers 0`。

仓库提供代码、汇总统计和仿真样本。训练与评估所用的原始皮肤镜图像、逐图预测和模型权重保存在本地。PanDerm 的模型和代码采用 CC BY-NC-ND 4.0 许可，基础权重由原项目提供。

非 MEL 包括其他皮肤疾病。`mel_score` 未经临床概率校准，仅供图像分类研究使用。
