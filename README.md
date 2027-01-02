# 基于多教师分组蒸馏的黑色素瘤图像分类

我在 [OrthKD（IJCAI 2026）](https://ijcai.org/proceedings/2026/774) 的双教师框架上设计了多教师分组蒸馏。训练时，三个教师用同一组参照图对齐特征，学生分别学习总体均值和两组的正偏差。推理时只运行 MobileNetV3-Large，输出单张皮肤镜图像的黑色素瘤（MEL）分数。

[三教师消融](#g3) · [实验设计](docs/e60-protocol.md) · [分章视频 · 98 秒 · 1080p](docs/stages/dermtriage.mp4?raw=true) · [系统架构](#architecture) · [十个环节](#stages) · [双教师消融](#stage-10) · [运行与复算](#verification)

<a name="g3"></a>

## 三教师消融实验

**本次实验未观察到固定分组带来稳定的排序提升。** 在 ISIC 2020 开发评估集上，固定分组的平均 AUROC 为 0.8817，逐教师投影为 0.8827。按种子配对后的平均差为 −0.00092，按患者重采样的 95% 区间为 [−0.00627, +0.00349]。若每次只查看分数最高的 1,545 张图像，两组平均都覆盖了 53 张 MEL 中的 50 张。

三个教师各自将输入图与同一组 32 张训练图像逐一比较，得到三个 32 维归一化相似度向量。逐教师投影分别拟合这三个向量，固定分组则拟合一个总体均值和两组教师各自高于总体均值的分量。两组使用同一批增强图像、同一份学生初始权重、同一位分类教师 E60 和相同数量的投影参数。训练池含 36,305 张图像。每组使用 3 个随机种子，每次训练更新 960 步。

| 学生训练方式 | AUROC | 平均精度 AP | 固定阈值检出 / 53 | 每百张提示数 | ISIC 2019 AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| A　仅标签 | 0.8678 | 0.2459 | 48.00 | 41.18 | 0.7903 |
| B　增加 E60 分类蒸馏 | 0.8811 | 0.2412 | 48.67 | 38.59 | 0.8009 |
| C　逐教师投影 | 0.8827 | 0.2568 | 47.67 | 38.49 | 0.8041 |
| D　只拟合共享均值 | 0.8825 | 0.2455 | 48.00 | 39.25 | 0.8004 |
| E　固定分组 | 0.8817 | 0.2487 | 48.33 | 40.91 | 0.7999 |
| P　交换两位教师的分组权重 | 0.8840 | 0.2514 | 48.67 | 42.22 | 0.8022 |
| F　逐图调整分组权重 | 0.8842 | 0.2590 | 49.33 | 39.69 | 0.8008 |

各列为三次训练的均值。前四个指标来自 206 名患者的 3,091 张评估图像。阈值在另外 206 名患者的 3,550 张图像上分别确定。最后一列来自 2,741 张跨年份图像。两套数据均用于开发。

按各自校准的阈值，E 三次都达到检出至少 48 张 MEL、提示不超过 1,545 张的目标，C 有一次达到。E 平均多检出 0.67 张，同时多提示 75 张。只使用标签和 E60 分类蒸馏的 B 也三次达标，每百张平均提示 38.59 张。

<details>
<summary>查看其余四种约束、逐次配对结果和历史难例</summary>

| 约束方式 | AUROC | 平均精度 AP | 固定阈值检出 / 53 | 每百张提示数 | ISIC 2019 AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| O　固定分组，对全部分支施加两两正交约束 | 0.8844 | 0.2501 | 49.00 | 41.25 | 0.8036 |
| V　固定分组，只对两个分组分支施加正交约束 | 0.8821 | 0.2464 | 48.67 | 42.36 | 0.8027 |
| R　固定分组，匹配目标相关性 | 0.8856 | 0.2406 | 48.33 | 39.76 | 0.8037 |
| G　逐图调整分组并匹配相关性 | 0.8819 | 0.2601 | 47.33 | 37.68 | 0.8016 |

主比较以 E 减 C 计算。检出和提示变化均以图像为单位，各模型单独校准后固定阈值。

| 种子 | AUROC 差 | 新检出 MEL | 新漏检 MEL | 提示总数变化 | 分数前 1,545 张覆盖量变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | −0.00602 | 2 | 0 | +88 | 0 |
| 137 | +0.00387 | 0 | 1 | −59 | +1 |
| 2027 | −0.00060 | 1 | 0 | +196 | −1 |

原双教师研究的四个学生共同排在前 1,545 张之外、两版 E60 都排入前 1,545 张的 MEL 图像共有 8 张。按上述三个种子的顺序，C 覆盖 8、7、8 张，E 覆盖 8、7、7 张，A 也覆盖 8、7、5 张。新训练池与早期研究不同，固定分组对这批图像没有表现出独有优势。

![三次训练的平均 AUROC 差与患者配对重采样区间。第一行为预设的固定分组减逐教师投影，其余为辅助或探索比较。](docs/e60-effects.svg)

</details>

**探索性比较中，自适应分组的 AUROC 三次都略高于固定分组。** F 相对 E 分别提高 0.00327、0.00070 和 0.00335，平均多检出 1 张 MEL，少提示 38 张。平均 AUROC 差为 +0.00244，95% 区间为 [−0.00360, +0.01006]，仍需独立数据检验。E 的阈值直接用于 ISIC 2019 时，每百张提示数从 40.91 增至 91.38，跨来源阈值迁移仍是主要问题。

[单页实验报告（下载后打开）](docs/e60-report.html) · [差值图](docs/e60-effects.svg) · [方案与判据](docs/e60-protocol.md) · [训练记录](results/e60-training.json) · [评分结果](results/e60-ablation.json) · [独立复算](results/e60-audit.json)

### 工作站与原型演示

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/application/workstation.jpg" />
  <source type="image/avif" media="(max-width: 700px)" srcset="docs/application/workstation-mobile.avif" />
  <source type="image/avif" srcset="docs/application/workstation.avif" />
  <source media="(max-width: 700px)" srcset="docs/application/workstation-mobile.webp" />
  <img src="docs/application/workstation.webp" width="960" alt="皮肤镜工作站三维仿真。探头下降至硅胶仿体表面，镜内视野放大色斑，屏幕依次显示五层特征响应和未校准的 MEL 分数 0.0378。">
</picture>

**皮肤镜工作站**　探头沿导轨下降 73 mm，接触环贴合仿体表面后，画面切换到镜内视野。设备和硅胶仿体用 Blender 建模。屏幕上的五层特征响应和 MEL 分数 **0.0378** 来自学生模型对[仿体图像](docs/application/phantom.png)的计算。该分数未经临床校准。

[工作站原片 · 18 秒](docs/application/workstation.mp4?raw=true) · [四张高清静帧](docs/application/README.md) · [推理记录](docs/application/phantom.json)

<a name="architecture"></a>

## 1. 分组蒸馏架构

项目源于第八届全球校园人工智能算法精英大赛 AI + 医学赛道。我负责轻量级学生网络的结构设计。备赛期间完成了双教师对照实验，比赛提交版本采用单个卷积神经网络。赛后，我设计了基于参照图的分组蒸馏方法。11 组训练条件中，A 仅使用标签，其余 10 组在标签监督之外加入 E60 分类蒸馏。

以下总图和动画演示早期原型，使用 6 张参照图，由 ConvNeXt-Small 提供类别蒸馏目标。正式消融中的特征蒸馏组使用 32 张参照图，三位特征教师为多来源训练的 ConvNeXt-Tiny（E60）、ConvNeXt-Small 和微调后的 PanDerm。

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/stages/stills/system-mobile.svg" />
  <source media="(max-width: 700px)" srcset="docs/stages/system-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/stages/stills/system.svg" />
  <img src="docs/stages/system.svg" width="1120" alt="训练时三个冻结的教师计算分组特征目标，ConvNeXt-Small 还提供类别监督。五项损失更新学生网络与投影层。推理时仅保留学生网络和分类头。第十段单独展示双教师消融。">
</picture>

OrthKD 为两个教师各设置一个学生投影，并在两个投影之间施加正交约束。[原论文第 6.6 节](https://arxiv.org/html/2607.25545v1#S6.SS6)将多教师扩展列为后续研究方向。我将学生投影按组设置，再单独保留一个共享分支，拟合所有教师的平均响应。

三位教师分成两组时，逐教师投影和分组投影都最多计算三对正交约束。若教师增加到十位，逐教师投影需要比较 45 对向量。固定两组时，分组方案仍只比较三对。教师端的前向计算量随教师数量增加。

<a name="stages"></a>

### 分环节动画

| 阶段 | 环节 | 数据来源 |
| --- | --- | --- |
| 参照集与教师 | [① 按病灶抽样](#stage-1) · [② 三教师编码](#stage-2) · [③ 特征对齐](#stage-3) | 原型的 6 张参照图与 1 张仿体图 |
| 监督目标 | [④ 软分组](#stage-4) · [⑤ 正偏差](#stage-5) | 同一张仿体图的三个相似度向量 |
| 训练更新 | [⑥ 学生投影](#stage-6) · [⑦ 联合损失](#stage-7) | HAM10000 训练子集，6 次更新 |
| 独立推理 | [⑧ 图像预处理](#stage-8) · [⑨ 分类输出](#stage-9) | 工作站仿体图与导出的学生模型 |
| 双教师对照 | [⑩ 阈值校准与配对评估](#stage-10) | ISIC 2020 开发集，M0 至 M3 |

[分章时间轴与绘图数据](docs/stages/README.md) · [静态总图](docs/stages/stills/system.svg) · [分组实现](derm/grouped.py) · [训练与推理](docs/run.md)

<details>
<summary>训练集汇总动画与网络结构图</summary>

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/animation/frames/align-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/animation/frames/align.svg" />
  <source media="(max-width: 700px)" srcset="docs/animation/distillation-mobile.svg" />
  <img src="docs/animation/distillation.svg" width="1120" alt="三教师分组蒸馏的四个阶段。三个教师用六张参照图对齐特征，按权重分成两组，监督一个共享分支和两个分组分支。导出的学生网络独立推理。">
</picture>

**三教师分组蒸馏**　[24 秒视频 · 1080p](docs/animation/method.mp4?raw=true) · [四幅分步图解](docs/animation/README.md) · [完整结构图](docs/grouped-distillation.svg)

动画中的相似度、分支目标和学生特征响应取自 12 张训练图像的汇总结果。第三幕按训练轮次显示共享、分组和正交三项损失的加权均值。

![多教师分组蒸馏结构。三个教师生成共享目标和两个分组目标，学生从 960 维特征生成三路投影。推理时只保留 MobileNetV3-Large 和二分类头。](docs/grouped-distillation.svg)

图 1　采用 6 张参照图时的特征蒸馏与推理路径。红色虚线表示教师目标对学生分支的监督。分类损失与正交损失单独计算。[LaTeX 源文件](docs/grouped-distillation.tex)

</details>

<a name="stage-1"></a>

### ① 按病灶抽样，建立固定参照集

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/stages/stills/01-anchors-mobile.svg" />
  <source media="(max-width: 700px)" srcset="docs/stages/01-anchors-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/stages/stills/01-anchors.svg" />
  <img src="docs/stages/01-anchors.svg" width="1120" alt="12 张图像来自 10 个病灶，其中 8 个各有 1 张照片，2 个各有 2 张。抽取 6 个不同的病灶，每个病灶取一张参照图。">
</picture>

[Lesions.anchors](derm/data.py) 先按数据来源和病灶编号归集照片。原型有 12 张训练图像，分属 10 个病灶。固定随机种子 42 后，程序不放回地抽取 6 个病灶，各取一张图像。三个教师始终使用相同的参照顺序。[静态图](docs/stages/stills/01-anchors.svg)

<details>
<summary>为什么先抽病灶，再取图像？</summary>

同一个病灶可能拍摄多次。直接按图像抽取，照片较多的病灶有更多机会占据参照位置。按病灶抽取可以让六个位置对应六个不同病灶。参照图关闭随机增强，训练批次中的图像仍按训练配置做随机翻转和颜色扰动。

</details>

<a name="stage-2"></a>

### ② 用三个冻结的教师提取特征

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/stages/stills/02-encoders-mobile.svg" />
  <source media="(max-width: 700px)" srcset="docs/stages/02-encoders-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/stages/stills/02-encoders.svg" />
  <img src="docs/stages/02-encoders.svg" width="1120" alt="ConvNeXt-Small、ConvNeXt-Tiny 和 PanDerm Base 对同一张仿体图各输出 768 维特征。每行的 24 根柱子展示每 32 维的均方根。">
</picture>

②至⑤用工作站的仿体图演示训练目标如何形成。三个教师通过 [encode](derm/models.py) 各自输出 768 维特征。图中每 32 维合成一段，绘制该段的均方根，每行按自身峰值归一化。后续计算仍使用完整向量。[静态图](docs/stages/stills/02-encoders.svg)

<details>
<summary>三位教师分别提供什么监督？</summary>

下文 T1、T2、T3 依次对应 ConvNeXt-Small、ConvNeXt-Tiny、PanDerm Base。三位教师都参与特征蒸馏。类别蒸馏只使用 ConvNeXt-Small 的二分类输出。三教师原型使用 PanDerm 的基础预训练编码器，文末 M2、M3 使用经过任务微调的 PanDerm。

</details>

<a name="stage-3"></a>

### ③ 将教师特征对齐到六个参照位置

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/stages/stills/03-alignment-mobile.svg" />
  <source media="(max-width: 700px)" srcset="docs/stages/03-alignment-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/stages/stills/03-alignment.svg" />
  <img src="docs/stages/03-alignment.svg" width="1120" alt="三个教师分别计算六个余弦相似度，按行减去均值并做 L2 归一化。两个矩阵同步标出同一参照位置。">
</picture>

第 2 列对应同一张参照图。三个教师给出的余弦相似度依次为 −0.343、−0.158 和 0.854。经过 [profile](derm/grouped.py) 处理后，三个值变为 −0.641、−0.651 和 0.620。[静态图](docs/stages/stills/03-alignment.svg)

<details>
<summary>为什么不直接对三个 768 维向量求平均？</summary>

不同网络的特征向量即使维数相同，对应位置也未必表示相同的图像特征。为使教师输出可以逐项比较，训练开始前先从不同病灶各选一张图像，组成固定的参照集。每个教师分别提取并缓存参照图特征。

对输入图像 $x$，教师 $i$ 计算其特征与每张参照图特征的余弦相似度。将所得向量减去自身均值，再做 L2 归一化，得到 $z_i$。各教师的第 $j$ 个分量都对应同一张参照图 $a_j$。

</details>

<a name="stage-4"></a>

### ④ 分配教师权重，计算共享均值和组内均值

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/stages/stills/04-weights-mobile.svg" />
  <source media="(max-width: 700px)" srcset="docs/stages/04-weights-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/stages/stills/04-weights.svg" />
  <img src="docs/stages/04-weights.svg" width="1120" alt="先分配每个教师的权重，再按组归一化。随后逐列比较总体均值与两组均值。两组内的权重比分别为 9 比 8 比 1 和 1 比 2 比 9。">
</picture>

[routing](derm/grouped.py) 允许一个教师同时参与两组。第 1 组中两个 ConvNeXt 教师合计占 94.44%，第 2 组中 PanDerm 占 75%。动画先跟踪三个教师的权重分配，再切换到仿体图的六列加权结果。[静态图](docs/stages/stills/04-weights.svg)

按 ConvNeXt-Small、ConvNeXt-Tiny、PanDerm Base 的顺序，将三个教师的归一化相似度向量记为 $z_1,z_2,z_3$。两组的加权均值分别为

$$
\begin{aligned}
m_1 &= (9z_1 + 8z_2 + z_3)/18,\\
m_2 &= (z_1 + 2z_2 + 9z_3)/12.
\end{aligned}
$$

<details>
<summary>分配系数为什么与实际组内权重不同？</summary>

原型采用 ConvNeXt-Small、ConvNeXt-Tiny 和 [PanDerm Base](https://github.com/SiyuanYan1/PanDerm) 作为教师。三个模型在总体均值 $c$ 中各占三分之一。分配系数 $q_{ik}$ 表示教师 $i$ 分配给第 $k$ 组的权重比例。每个教师的分配系数之和为 1，计算组内均值时再按列归一化。

| 教师 | 第 1 组分配系数 | 第 2 组分配系数 | 第 1 组归一化权重 | 第 2 组归一化权重 |
| --- | ---: | ---: | ---: | ---: |
| ConvNeXt-Small | 0.9 | 0.1 | 50.00% | 8.33% |
| ConvNeXt-Tiny | 0.8 | 0.2 | 44.44% | 16.67% |
| PanDerm Base | 0.1 | 0.9 | 5.56% | 75.00% |

第 1 组的分配系数之和为 1.8，因此 ConvNeXt-Small 在组内的实际权重为 $0.9/1.8=0.5$。

共享分支拟合总体均值 $c=(z_1+z_2+z_3)/3$。第 $k$ 个分组分支拟合 $p_k=\max(m_k-c,0)$，按分量保留高于总体均值的部分。

</details>

<a name="stage-5"></a>

### ⑤ 保留各组高于总体均值的部分

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/stages/stills/05-targets-mobile.svg" />
  <source media="(max-width: 700px)" srcset="docs/stages/05-targets-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/stages/stills/05-targets.svg" />
  <img src="docs/stages/05-targets.svg" width="1120" alt="仿体图的六个参照位置。负值置零后，第 1 组在第 1、4、6 个位置为正，第 2 组在第 2、3、5 个位置为正。两个分组目标的内积为零。">
</picture>

每行对应一张参照图。第 2 行中，第 1 组低于总体均值 0.3515，目标取 0。第 2 组高出 0.5272，目标保留 0.5272。[decompose](derm/grouped.py) 逐图逐列计算正偏差。图中比较的是两个完整的六维目标向量。[静态图](docs/stages/stills/05-targets.svg)

<details>
<summary>两组偏差方向相反，为什么正交损失反而最大？</summary>

在当前权重下，两组偏差满足 $m_2-c=-1.5(m_1-c)$。如果直接拟合这两个非零向量，目标方向相反，余弦相似度为 −1，平方后达到最大值 1。将负差值置零后，同一位置至多有一组为正，两个分组目标的内积为零。训练时，正交损失约束学生分支的输出。两组目标之间正交，学生输出仍需通过训练拟合。

[逐列计算与损失函数](docs/grouped.md) · [归一化相似度向量](docs/animation/phantom_profiles.json) · [分组实现](derm/grouped.py) · [教师配置](configs/grouped.json)

</details>

<a name="stage-6"></a>

### ⑥ 拆分学生投影，计算正交损失

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/stages/stills/06-projection-mobile.svg" />
  <source media="(max-width: 700px)" srcset="docs/stages/06-projection-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/stages/stills/06-projection.svg" />
  <img src="docs/stages/06-projection.svg" width="1120" alt="逐批展示三个学生分支的输出均值和三种配对的平方余弦。每批四张图，共十二个有效配对。">
</picture>

⑥和⑦展示三教师原型的[六次训练更新](results/stage_trace.json)。[GroupedHeads](derm/grouped.py) 把 960 维特征投影为 18 维，再拆成一个共享分支和两个分组分支。图中矩阵显示每批四张图的投影均值。正交项先在每张图内计算平方余弦，再对有效配对求平均。[静态图](docs/stages/stills/06-projection.svg)

<details>
<summary>三路投影需要多少参数？哪些配对参与计算？</summary>

学生分类头接收 960 维特征。训练时从同一特征引出一个线性层，将输出拆分成三个等长向量。每个向量的长度等于参照图数量 $A$。计入偏置后，投影层包含 $(960+1)\times 3A$ 个可训练参数。

| 配置 | 参照图数量 | 线性层输入与输出 | 单张图像的投影形状 | 训练时新增参数 |
| --- | ---: | --- | --- | ---: |
| 原型验证 | 6 | 960 → 18 | 3 × 6 | 17,298 |
| 仓库默认配置 | 32 | 960 → 96 | 3 × 32 | 92,256 |

仅当两个分支的目标向量范数均大于 $10^{-5}$ 时，该对输出才参与正交损失计算。正交项取整批有效配对的平方余弦均值。若无有效配对，该项为零。本次六批各有 12 个有效配对。

</details>

<a name="stage-7"></a>

### ⑦ 合并五项损失，更新学生网络

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/stages/stills/07-update-mobile.svg" />
  <source media="(max-width: 700px)" srcset="docs/stages/07-update-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/stages/stills/07-update.svg" />
  <img src="docs/stages/07-update.svg" width="1120" alt="两轮共六次更新。五项损失按权重相加，反向传播后将全局梯度范数裁剪至 5，AdamW 更新学生和训练投影层。">
</picture>

第 1 批的加权总损失为 4.62095，第 4 批回升至 3.28438，第 6 批为 0.96011。[训练程序](derm/train.py)在反向传播后将全局梯度范数限制在 5 以内，再由 AdamW 更新学生网络和投影层。重放六次更新后，学生模型的 312 个状态张量与存档逐项相同。[静态图](docs/stages/stills/07-update.svg)

蒸馏阶段冻结三个教师，仅更新学生网络和训练投影层。[训练目标](derm/losses.py)由五项损失加权组成。

$$
\begin{aligned}
L={}&0.2L_{\mathrm{CE}}+0.4L_{\mathrm{KD}}\\
&+0.2L_{\mathrm{shared}}+0.1L_{\mathrm{group}}\\
&+0.1L_{\mathrm{orth}}.
\end{aligned}
$$

<details>
<summary>五项损失分别更新哪些参数？</summary>

分类项包括真实标签的交叉熵和 ConvNeXt-Small 的类别分布蒸馏损失。蒸馏温度为 3，KL 散度乘以温度的平方。共享项取 $u_0$ 与 $c$ 的平方欧氏距离。分组项分别计算 $u_1$ 和 $u_2$ 与各自目标的平方欧氏距离，再取两者的平均值。

两项分类损失通过分类头更新学生特征提取器。共享、分组与正交三项通过投影层更新同一个特征提取器。三个教师始终冻结。

</details>

<a name="stage-8"></a>

### ⑧ 从采集视野得到模型输入

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/stages/stills/08-input-mobile.svg" />
  <source media="(max-width: 700px)" srcset="docs/stages/08-input-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/stages/stills/08-input.svg" />
  <img src="docs/stages/08-input.svg" width="1120" alt="仿体图像由 1024 像素见方缩放至 224 像素见方，依次展示红、绿、蓝三个通道的像素直方图和标准化均值。">
</picture>

[预处理程序](derm/data.py)将仿体中央 22 mm × 22 mm 的图像用双线性插值缩放到 224 × 224，再按 RGB 三个通道分别标准化。直方图依次显示各通道 50,176 个像素的分布。[静态图](docs/stages/stills/08-input.svg)

<details>
<summary>标尺和探头刻度会进入模型吗？</summary>

模型直接读取[原始仿体图](docs/application/phantom.png)。工作站界面的刻度、标尺和说明文字在图像外单独绘制。为便于观察，图中将每个 16 × 16 像素区域按 RGB 三通道求平均，得到 14 × 14 的色块。学生网络读取完整的 224 × 224 输入。

</details>

<a name="stage-9"></a>

### ⑨ 导出学生模型，完成单图分类

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/stages/stills/09-classifier-mobile.svg" />
  <source media="(max-width: 700px)" srcset="docs/stages/09-classifier-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/stages/stills/09-classifier.svg" />
  <img src="docs/stages/09-classifier.svg" width="1120" alt="逐层放大五幅特征响应图。最后一层池化为 960 维向量，分类头输出两个分数，softmax 后 MEL 分数为 0.0378。">
</picture>

在同一张仿体图上，学生网络将特征图从 112 × 112 逐级缩小到 7 × 7。全局平均池化后，分类头接收 960 维特征，输出非 MEL 和 MEL 的两个原始分数 1.6629、−1.5727。经过 softmax，MEL 分数为 **0.0378**。[静态图](docs/stages/stills/09-classifier.svg)

<details>
<summary>为什么部署时可以移除三个教师和投影层？</summary>

[训练程序](derm/train.py)导出的 `student.pt` 只包含学生参数和实验组名。[推理程序](derm/predict.py)将输入转换为 224 × 224 的 RGB 图像，按 ImageNet 均值和标准差归一化，输出 softmax 的第 2 列 `mel_score`。推理无需教师权重、参照图或蒸馏投影层。

训练投影与分类头并联，共用学生网络的池化特征。三个投影不在分类头的输入路径上。图中每层的空间响应均方根只按本层的最大值归一化，用于定位该层的相对高值区域。

</details>

## 2. 三教师原型验证

原型从 HAM10000 训练集中选取 10 个病灶的 12 张图像，其中 6 张作为固定参照图。PanDerm 使用基础预训练权重。训练采用 CPU 和单精度浮点计算，随机种子为 42。按每批 4 张、每轮 3 批训练 2 轮，共完成 [6 次参数更新](results/grouped_training.json)。

对这 12 张图像关闭随机增强并执行前向计算，每个教师输出的特征张量形状为 `[12, 768]`。分组目标的形状为 `[12, 3, 6]`，三个维度依次表示图像、分支和参照图。以相同的归一化相似度向量为输入，用[④的公式](#stage-4)以双精度复算分组目标，与 PyTorch 单精度实现的最大绝对差为 $1.36\times10^{-7}$。

导出的学生模型含 4,204,594 个参数，可独立加载。12 张图像对应的分类输出形状为 `[12, 2]`。这次小样本实验用于验证分组计算、训练和模型导出。后续[三教师消融](docs/e60-protocol.md)另用 36,305 张图像组成训练池，三次重复均从 E17 初始权重开始。

<a name="stage-10"></a>

## 3. 双教师消融实验

### ⑩ 校准阈值并比较同一批评估图像

<picture>
  <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/stages/stills/10-evaluation-mobile.svg" />
  <source media="(max-width: 700px)" srcset="docs/stages/10-evaluation-mobile.svg" />
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/stages/stills/10-evaluation.svg" />
  <img src="docs/stages/10-evaluation.svg" width="1120" alt="M0 至 M3 各自在校准集选取阈值，再对相同的 3091 张评估图像统计检出、误报和 AUROC。">
</picture>

[评估程序](derm/evaluate.py)在校准集的 69 张 MEL 图像中要求至少检出 63 张。每个模型取满足该条件的最高阈值。动画依次显示 M0 至 M3 的阈值和评估结果。[静态图](docs/stages/stills/10-evaluation.svg)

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

<a name="verification"></a>

## 4. 运行与验证

使用 Python 3.11 或更高版本，在仓库根目录执行以下命令。`docs.animation.example` 读取三个教师对仿体图的归一化相似度，逐列输出共享目标和分组目标。复算与测试均无需下载数据集或模型权重。

```bash
python -m pip install -r requirements.txt
python -m docs.animation.example
python -m docs.stages.records
python -m unittest discover -s tests -v
```

`docs.stages.records` 核对教师相似度、每批损失、正交配对数、梯度范数、仿体分数和消融计数。视频各章、宽屏与手机动图、静态图和绘图命令见[分环节说明](docs/stages/README.md)。

按[运行说明](docs/run.md)准备本地图像清单、学生初始权重和教师权重。以下命令使用 CUDA 训练分组模型，使用 CPU 执行单图推理。默认配置需要至少 32 个不同的训练病灶。教师权重顺序与 `configs/grouped.json` 一致，输出目录由程序新建。

```bash
python -m derm.train --arm grouped --manifest data/train.csv --student runs/init/model.pt --teachers runs/small/model.pt runs/tiny/model.pt data/panderm_base.pth --config configs/grouped.json --out runs/grouped --device cuda
python -m derm.predict runs/grouped/student.pt data/image.jpg
```

复用第 2 节的小规模配置时，将配置副本中的 `anchors` 设为 `6`，通过 `--config` 指定该副本，并将训练命令中的 `--device cuda` 替换为 `--device cpu --batch 4 --steps 3 --epochs 2 --workers 0`。

仓库提供代码、汇总统计和仿真样本。原始皮肤镜图像、逐图预测和模型权重保留在私有环境中。PanDerm 的模型和代码采用 CC BY-NC-ND 4.0 许可，基础权重由原项目提供。

非 MEL 包括其他皮肤疾病。`mel_score` 未经临床概率校准，仅供图像分类研究使用。
