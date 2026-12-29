# 皮肤镜图像采集与模型推理

[项目首页](../../README.md) · [18 秒视频 · 1080p](workstation.mp4?raw=true) · [工作站全景](workstation.jpg) · [仿体图像](phantom.png) · [推理记录](phantom.json)

工作站、探头和硅胶仿体均用 Blender 建模。探头对准仿体中央的色斑后，工作站显示该区域的放大图。三教师分组蒸馏原型导出的 MobileNetV3-Large 以这张图为输入，计算五层特征响应和黑色素瘤（MEL）分数。

![工作站全景。左侧是升降探头与仿体台，右侧屏幕显示采集视野、特征响应和 MEL 分数。](workstation.jpg)

## 采集视野

探头沿导轨下降 73 mm，环形照明随之点亮。透明接触环贴合仿体表面后，镜头在第 7.6 秒切换到探头内部，显示刻度环与中央色斑。

| [6.2 秒 · 接触前](contact.jpg) | [8.0 秒 · 镜内视野](field.jpg) |
| --- | --- |
| ![透明接触环接近仿体，环形照明照亮中央色斑](contact.jpg) | ![镜内视角下的刻度环与仿体表面的色斑](field.jpg) |

正交相机将仿体表面中央 22 mm × 22 mm 的区域渲染成一张 1024 × 1024 的 RGB 图像。图像下方的 5 mm 标尺按这个视野宽度绘制。标尺、界面文字和探头刻度均在模型输入图像之外。

## 单图推理

[预处理程序](../../derm/data.py)用双线性插值将仿体图像缩放至 224 × 224，再按 ImageNet 的通道均值和标准差归一化。[推理程序](../../derm/predict.py)对两个类别的输出做 softmax，取第 2 列作为 `mel_score`。本次输出为 `0.03784693032503128`，屏幕保留四位小数。

![屏幕特写。左侧显示 22 mm 见方的仿体视野，右侧显示五个尺度的特征响应和 MEL 分数 0.0378。](output.jpg)

五幅色块图从左到右对应 112 × 112、56 × 56、28 × 28、14 × 14 和 7 × 7 的特征图。[特征统计程序](../animation/responses.py)将每层特征图划分成 7 × 7 个区域，按区域计算所有通道和像素的响应均方根，再除以该层的最大值。暖色表示这一层内响应较强的区域。

分类头接收最后一层经过全局平均池化得到的 960 维向量。为方便逐层查看，动画在第 9.6 秒开始依次展示这次前向计算的中间结果，第 12.4 秒显示分类分数。仿体没有临床标签，分数仅用于核对单图推理流程。模型训练和性能评估见[实验记录](../experiments.md)。

## 重建画面

仓库包含仿体图、单图统计和三维场景源文件。以下命令在仓库根目录执行，使用 Python 3.11 或更高版本、Pillow、XeLaTeX、TikZ、pgfplots、xeCJK、微软雅黑、Segoe UI、Poppler、Blender 4.5 LTS 和 FFmpeg。示例使用 OptiX 渲染。使用 CPU 时，将 `--device OPTIX` 改为 `--device CPU`。

```bash
python docs/application/display.py .work/application
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P docs/application/workstation.py -- still .work/application --device OPTIX --samples 128 --frames 397 150 192 332
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P docs/application/workstation.py -- movie .work/application --device OPTIX --samples 64
python docs/application/encode.py .work/application
```

[屏幕构建程序](display.py)先核对输入图像的 SHA-256 摘要，再用 [TikZ](screen.tex) 生成七幅屏幕画面。[Blender 场景](workstation.py)按每秒 24 帧渲染 432 帧，可用 `--start` 和 `--end` 指定起止帧，帧号从 1 开始。

[编码程序](encode.py)将同一组画面输出为 1920 × 1080 的 MP4 和两版循环 WebP。四幅 JPEG 静帧单独以 2880 × 1620 渲染。输出文件保存在 `.work/application/export/`。

### 重建带读数的首页动画

[说明条](captions.tex)与工作站共用[探头行程和屏幕切换时间](workstation_motion.py)。说明条显示接触环与仿体表面的距离、采集视野、各层特征图的尺寸和 MEL 分数。时间按演示节奏编排。每帧的距离取自三维场景，模型输出取自[单图记录](phantom.json)。

以下命令直接使用仓库内的原片，另需 PyMuPDF 和带 libaom-av1 编码器的 FFmpeg。输出目录为 `.work/application/captions/export/`。

```bash
python -m pip install PyMuPDF
python docs/application/captions.py .work/application
```

首页优先加载 [960 × 694 宽屏版](workstation.avif)或 [672 × 574 窄屏版](workstation-mobile.avif)，视口分界为 700 像素。兼容版本使用 WebP，启用“减少动态效果”时显示全景静帧。独立的[预处理](../../README.md#stage-8)与[学生推理](../../README.md#stage-9)动画分别展示三个颜色通道和五个尺度的响应。

### 重新计算模型输出

重建画面可以直接使用仓库中的 `phantom.json`。要重新计算分数和五层特征响应，需按[训练说明](../run.md)准备分组模型的 `student.pt` 和 Python 依赖。

```bash
python -m derm.predict runs/grouped/student.pt docs/application/phantom.png
python -m docs.animation.responses runs/grouped/student.pt .work/score --phantom docs/application/phantom.png
```

`phantom.json` 分别记录仿体图和导出模型的 SHA-256 摘要。训练记录中的 `student_sha256` 对应训练前的初始权重。更换模型权重后，输出分数与特征响应也会改变。
