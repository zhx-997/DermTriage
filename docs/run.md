# 用自己的皮肤镜图像训练和评估模型

用 Python 3.11 或更高版本，在仓库根目录安装依赖并运行测试。测试直接读取仓库中的配置和实验统计，无需准备照片和模型权重。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

原来的四组实验在 GPU 上用 CUDA 混合精度训练。我们也在 CPU 上检查了小规模训练和单图推理，使用的版本为 Python 3.14、PyTorch 2.14.1 CPU、torchvision 0.29.1、timm 1.0.32、NumPy 2.5.4、Pillow 13.0.0 和 scikit-learn 1.9.1。

仓库没有分发原实验的图像清单和模型权重。[实验汇总](../results/ablation.json)中保留了权重文件和病灶抽样顺序的 SHA-256 校验值。下面的命令用来在自己的数据上训练一组新模型。

## 1. 按患者划分数据，填写图像清单

选用有权使用的皮肤镜图像，先检查不同来源间有没有重复照片，再按患者划分训练集、校准集和评估集。同一名患者的全部图像放在同一个集合里。如果没有患者编号，至少把同一病灶的照片放在一起。此时无法判断不同集合里是否有同一名患者。

每份清单都是带表头的 UTF-8 CSV 文件，一行对应一张照片。相对路径从清单所在目录算起。

| 文件 | 必填列 | 用途 |
| --- | --- | --- |
| `data/train.csv` | `path,source,lesion_id,label,split` | 训练教师和学生。每行的 `split` 都填 `train`，同一来源下同一病灶的标签须一致 |
| `data/calibrate.csv` | `path,image_id,label` | 为每个模型分别选取分类阈值 |
| `data/select.csv` | `path,image_id,label` | 固定各自的阈值，比较不同模型对同一批图像的判断 |

黑色素瘤（MEL）的标签填 1，其他类别填 0。三个集合都要包含这两类图像。每张校准和评估图像要有唯一的 `image_id`。如果要按患者计算置信区间，给这两份清单都加上 `patient_id`。

评估程序会检查校准集和评估集是否有重复的图像编号。提供了患者编号时，程序还会检查两边是否有相同的患者。它不读取训练清单，训练图像和其余图像之间的重复需要在划分数据时排除。

## 2. 准备学生和教师的初始权重

模型输入为 224 × 224 的 RGB 图像，两个输出类别依次是 non-MEL、MEL。已有相应权重时，可以直接从第 3 节开始。程序接受 PyTorch 参数字典，也可以从检查点的 `state_dict` 字段读取参数。二分类模型的参数名和形状须与网络结构一致。

做 M0 至 M3 四组对照，需要 MobileNetV3-Large、ConvNeXt-Small 和微调后的 PanDerm。第三条命令训练的 ConvNeXt-Tiny 只在三教师分组实验中使用。

前三条命令通过 torchvision 获取 ImageNet 预训练权重。第四条需要先从 [PanDerm 原项目](https://github.com/SiyuanYan1/PanDerm)获取 Base 编码器，把原始参数字典保存为 `data/panderm_base.pth`。程序先单独训练分类头 1 轮，随后将最后 4 个 Transformer 块和分类头一起微调 5 轮。这里重新训练卷积网络的设置与原实验 E17 有差异，得到的学生初始权重也会不同。

每个训练命令都会新建自己的输出目录。重复训练时，给新一轮实验指定另一个目录。

```bash
python -m derm.prepare --kind mobilenet_v3_large --manifest data/train.csv --out runs/init --device cuda
python -m derm.prepare --kind convnext_small --manifest data/train.csv --out runs/small --device cuda
python -m derm.prepare --kind convnext_tiny --manifest data/train.csv --out runs/tiny --device cuda
python -m derm.prepare --kind panderm --base data/panderm_base.pth --manifest data/train.csv --out runs/vit --device cuda
```

准备权重时，每轮打乱病灶顺序，每个病灶最多抽一次。默认每轮 240 批、每批 32 张，所以训练清单至少要有 7,680 个病灶。只有少量图像、想先在 CPU 上检查程序时，把命令末尾的设备参数换成 `--steps 1 --batch 4 --epochs 1 --workers 0 --device cpu`。这时每批 4 张，至少要有 4 个不同的病灶。

## 3. 训练四组学生模型和分组模型

下面四条命令分别训练 M0 至 M3。它们读取同一份学生初始权重，各自独立训练。M0 只用图像标签，M1 用到卷积教师的分类输出，M2 和 M3 还需要微调后的 PanDerm。要比较四组结果，应保持设备、随机种子、工作进程数、训练清单和每批图像数一致。

```bash
python -m derm.train --arm M0 --manifest data/train.csv --student runs/init/model.pt --out runs/M0 --device cuda
python -m derm.train --arm M1 --manifest data/train.csv --student runs/init/model.pt --teachers runs/small/model.pt --out runs/M1 --device cuda
python -m derm.train --arm M2 --manifest data/train.csv --student runs/init/model.pt --teachers runs/small/model.pt runs/vit/model.pt --out runs/M2 --device cuda
python -m derm.train --arm M3 --manifest data/train.csv --student runs/init/model.pt --teachers runs/small/model.pt runs/vit/model.pt --out runs/M3 --device cuda
```

三教师实验按[配置文件](../configs/grouped.json)中的教师顺序传入权重，依次是 ConvNeXt-Small、ConvNeXt-Tiny 和 PanDerm Base。默认从 32 个不同的训练病灶中各取 1 张参照图。

```bash
python -m derm.train --arm grouped --manifest data/train.csv --student runs/init/model.pt --teachers runs/small/model.pt runs/tiny/model.pt data/panderm_base.pth --config configs/grouped.json --out runs/grouped --device cuda
```

我们在 CPU 上做小规模检查时，用了 6 张参照图。如果采用相同设置，复制一份配置文件，把 `anchors` 改成 6，用 `--config` 指定副本，并把命令末尾的设备参数换成 `--steps 3 --epochs 2 --batch 4 --workers 0 --device cpu`。参照图数量不能超过训练病灶数。

如果希望用微调后的 PanDerm，把配置文件中第三位教师的 `kind` 从 `panderm_base` 改成 `panderm`，同时把第三份权重换成 `runs/vit/model.pt`。每位教师的可靠性权重必须为正，分给各组的比例之和为 1。每组至少要有一位教师参与。

训练结束后，`student.pt` 保存学生参数和组名。`metrics.json` 记录各项损失乘以系数后的均值、更新次数，以及初始权重文件和病灶抽样顺序的校验值。比较四组结果前，先核对学生初始权重和病灶抽样顺序的校验值是否一致。

## 4. 给单张图像打分，比较 M2 和 M3

第一条命令用 M3 在 CPU 上给一张照片打分。接下来四条命令让 M2、M3 分别给校准集和评估集打分，输出四份预测表。最后一条命令先用校准集选取阈值，再按图像编号比较评估集上的预测结果。预测表含图像编号，还可能含患者编号，请保存在本地。程序不会覆盖已有的预测表。

```bash
python -m derm.predict runs/M3/student.pt data/image.jpg
python -m derm.score runs/M2/student.pt data/calibrate.csv runs/M2/cal.csv
python -m derm.score runs/M2/student.pt data/select.csv runs/M2/sel.csv
python -m derm.score runs/M3/student.pt data/calibrate.csv runs/M3/cal.csv
python -m derm.score runs/M3/student.pt data/select.csv runs/M3/sel.csv
python -m derm.evaluate --arms M2 M3 --calibrate runs/M2/cal.csv runs/M3/cal.csv --select runs/M2/sel.csv runs/M3/sel.csv --bootstrap 2000
```

MEL 分数取 softmax 输出的第二列。批量评分默认在 CPU 上用单精度计算。要使用原实验的自动混合精度推理，在四条批量评分命令末尾都加上 `--device cuda`。靠近阈值的图像可能因计算精度不同而改变分类结果，同一次比较应使用相同的精度。

评估程序按命令中的顺序，用后一组的 AUROC 减去前一组的 AUROC。这里计算的是 M3 减 M2。没有患者编号时，去掉 `--bootstrap 2000`，仍可查看图像级指标，以及哪些类别的检出和误报发生了变化。

[返回主页](../README.md)
