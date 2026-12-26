# 训练与评估

在仓库根目录执行以下命令。Python 需为 3.11 或以上版本。整理时用 Python 3.14、PyTorch 2.14.1 CPU、torchvision 0.29.1、timm 1.0.32、NumPy 2.5.4、Pillow 13.0.0 和 scikit-learn 1.9.1 验证了小规模训练及推理。历史四组训练使用 CUDA 与混合精度。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

上述测试无需下载影像。要训练模型，需自行准备有权使用的图像和清单。下列命令用于在自己的数据上重新训练。历史训练的具体划分及检查点没有随仓库分发，[实验汇总](../results/ablation.json)保留了历史权重和病灶抽样顺序的 SHA-256 摘要。

## 1. 准备本地数据

各清单使用带表头的 UTF-8 CSV，每行一张图，路径相对于该清单所在目录。先按患者划分训练、校准和评估分区。无法获得患者编号时至少保证同一病灶只出现在一个分区，并注明无法确认患者独立性。划分前检查不同来源的重复图像。

| 文件 | 必填列 | 含义 |
| --- | --- | --- |
| `data/train.csv` | `path,source,lesion_id,label,split` | `split` 必须为 `train`。每个来源内按病灶分组，一个病灶只对应一个标签 |
| `data/calibrate.csv` | `path,image_id,label` | 拟合每个模型的阈值 |
| `data/select.csv` | `path,image_id,label` | 使用固定阈值比较模型 |

标签为整数，MEL 为 1，其他为 0。需要按患者计算区间时，校准和评估清单均须增加 `patient_id`。每个分区内 `image_id` 唯一。代码会检查预测表中的图像和患者编号是否跨校准、评估分区重复。训练集与评估集的跨来源去重需在制作清单时完成。

## 2. 准备起始模型

已有权重可跳到下一节。二分类模型输入为 224 × 224 RGB，类别顺序为 non-MEL、MEL。加载器接受 PyTorch 的参数字典或含 `state_dict` 字段的检查点，按模型结构严格加载。

以下命令给出新训练的起点。前三条会从 torchvision 下载 ImageNet 权重。最后一条需要从 [PanDerm 原项目](https://github.com/SiyuanYan1/PanDerm)获取 Base 编码器，将原始参数字典保存为 `data/panderm_base.pth`。PanDerm 先训练分类头 1 轮，再训练最后 4 个 Transformer 块和分类头 5 轮。此处提供的卷积网络训练设置用于重新准备权重，与历史 E17 训练过程有差异。

```bash
python -m derm.prepare --kind mobilenet_v3_large --manifest data/train.csv --out runs/init --device cuda
python -m derm.prepare --kind convnext_small --manifest data/train.csv --out runs/small --device cuda
python -m derm.prepare --kind convnext_tiny --manifest data/train.csv --out runs/tiny --device cuda
python -m derm.prepare --kind panderm --base data/panderm_base.pth --manifest data/train.csv --out runs/vit --device cuda
```

教师准备阶段每轮打乱病灶顺序，每个病灶最多抽取一次。默认每轮 240 批、每批 32 张，需要至少 7,680 个病灶。小样本功能检查可显式设置 `--steps 1 --batch 4 --epochs 1 --workers 0 --device cpu`。所有训练命令都要求输出目录尚未存在。

## 3. 从同一学生起点训练

```bash
python -m derm.train --arm M0 --manifest data/train.csv --student runs/init/model.pt --out runs/M0 --device cuda
python -m derm.train --arm M1 --manifest data/train.csv --student runs/init/model.pt --teachers runs/small/model.pt --out runs/M1 --device cuda
python -m derm.train --arm M2 --manifest data/train.csv --student runs/init/model.pt --teachers runs/small/model.pt runs/vit/model.pt --out runs/M2 --device cuda
python -m derm.train --arm M3 --manifest data/train.csv --student runs/init/model.pt --teachers runs/small/model.pt runs/vit/model.pt --out runs/M3 --device cuda
```

三教师扩展的权重顺序与[配置](../configs/grouped.json)的行顺序一致。默认从 32 个不同训练病灶取参照图。小规模验证时可复制配置并把 `anchors` 设为 6，再用 `--config` 指向该文件。训练记录中的小规模运行使用 `--steps 3 --epochs 2 --batch 4 --workers 0 --device cpu`。

```bash
python -m derm.train --arm grouped --manifest data/train.csv --student runs/init/model.pt --teachers runs/small/model.pt runs/tiny/model.pt data/panderm_base.pth --config configs/grouped.json --out runs/grouped --device cuda
```

若要让分组模型使用微调后的 PanDerm，将第三行的 `kind` 从 `panderm_base` 改成 `panderm`，并把第三份权重换成 `runs/vit/model.pt`。可靠性权重必须为正，每位教师的各组比例之和必须为一。

每次训练输出 `student.pt` 和 `metrics.json`。前者只包含学生参数和组名，后者记录各损失项乘系数后的均值、更新次数、起始权重摘要及病灶抽样顺序摘要。对照实验应固定设备、种子、工作进程数、训练清单和批次大小，并检查抽样顺序摘要一致。

## 4. 单图推理与配对比较

```bash
python -m derm.predict runs/M3/student.pt data/image.jpg
python -m derm.score runs/M2/student.pt data/calibrate.csv runs/M2/cal.csv
python -m derm.score runs/M2/student.pt data/select.csv runs/M2/sel.csv
python -m derm.score runs/M3/student.pt data/calibrate.csv runs/M3/cal.csv
python -m derm.score runs/M3/student.pt data/select.csv runs/M3/sel.csv
python -m derm.evaluate --arms M2 M3 --calibrate runs/M2/cal.csv runs/M3/cal.csv --select runs/M2/sel.csv runs/M3/sel.csv --bootstrap 2000
```

评分默认在 CPU 上用单精度计算。加 `--device cuda` 可按历史设置启用自动混合精度推理。两种精度可能在阈值附近产生不同结果，同一次比较应固定精度。评估命令按输入顺序对相邻模型报告 AUROC 差的区间。没有患者编号时省略 `--bootstrap 2000`，仍可计算图像级指标和配对提示计数。

分类得分是 softmax 的第二列。每个模型需在自己的校准分区重新拟合阈值。逐图预测表含图像编号和可能存在的患者编号，请仅在本地保存。

[返回主页](../README.md)
