import json

from lxml import etree

from . import student, teachers
from .plate import BLUE, TEAL, RUST, PURPLE, RED, SUB, INK, FAINT, HERE, Plate, poster
from .records import EVAL, FLAGS, SCORES, SAMPLE, verify


def architecture(p):
    p.panel(0).heading("训练时的两条监督路径", "更新学生与投影")
    p.panel(1).heading("导出后单图推理", "仅运行学生网络")
    boxes = [
        (0, 4, 71, 139, "01 参照图", BLUE), (0, 186, 71, 139, "02 教师", BLUE),
        (0, 368, 71, 139, "03 对齐", BLUE), (0, 368, 161, 139, "04 加权", TEAL),
        (0, 186, 161, 139, "05 目标", TEAL), (0, 4, 256, 139, "06 投影", PURPLE),
        (0, 186, 256, 139, "07 损失", RED),
        (1, 5, 76, 185, "08 图像预处理", BLUE), (1, 249, 76, 257, "09 学生网络与分类头", TEAL),
        (1, 7, 248, 203, "10 阈值校准与评估", RUST),
    ]
    for panel, x, y, width, title, color in boxes:
        p.panel(panel).chip(x,y,width,title,color,False,48)
    p.panel(0)
    for x1,y1,x2,y2 in [(143,95,186,95),(325,95,368,95),(438,119,438,161),
                        (368,185,325,185),(255,209,255,256),(143,280,186,280)]:
        p.arrow(x1,y1,x2,y2,moving=True)
    p.chip(4,161,139,"学生特征",PURPLE,False,48)
    p.arrow(73,209,73,256,PURPLE,moving=True)
    p.path("M255 119 V138 H164 V231 H209 V251",color=BLUE,width=1.8)
    p.path("M255 119 V138 H164 V231 H209 V251",color="#ffffff",width=2,cls="travel")
    p.path("M205 248 L209 256 L213 248 Z",BLUE)
    p.text(105,140,"类别蒸馏",17,SUB)
    p.path("M325 281 H383 V326 H74 V306",color=RED,width=2)
    p.path("M325 281 H383 V326 H74 V306",color="#ffffff",width=2.3,cls="travel")
    p.path("M68 311 L74 302 L80 311 Z",RED)
    p.text(448,290,"梯度更新",18,RED,bold=True)
    p.panel(1)
    p.arrow(190,100,248,100,BLUE,moving=True)
    p.arrow(377,124,377,152,TEAL,moving=True)
    p.text(375,178,f"MEL  {SAMPLE['mel_score']:.4f}",26,TEAL,bold=True)
    p.text(97,174,"仿体单图",20,SUB)
    p.rule(7,208,508,208,FAINT)
    p.text(361,258,"M0 至 M3  独立对照",20,INK,bold=True)
    p.text(361,296,"3,091 张评估图像",19,SUB)
    for i,(panel,x,y,w,title,color) in enumerate(boxes):
        p.panel(panel,i).chip(x,y,w,title,color,True,48)


def evaluation(p):
    student.evaluation(p,EVAL,SCORES,FLAGS)


# slug, heading, scope, footer lines, number of measured states, loop seconds,
# static state index, drawing function. Stage 05 is typeset separately with TikZ.
CHAPTERS = [
    ("system", "分组蒸馏的训练与推理路径", "DermTriage", ("01—07  训练三个投影分支", "08—09  学生推理      10  双教师消融"), 10,20,6,architecture),
    ("01-anchors", "按病灶抽样与固定参照图", "数据准备", ("每个入选病灶取一张参照图", "训练中的随机增强只作用于批次输入"),6,9,5,teachers.sampling),
    ("02-encoders", "三个教师如何编码同一张图", "仿体算例", ("三个编码器各自输出 768 维特征", "条形表示每段特征的均方根"),3,6,2,teachers.encoders),
    ("03-alignment", "用参照图对齐不同网络的特征", "仿体算例", ("先减去行均值，再除以向量长度", "蓝色表示正值，橙色表示负值"),6,9,1,teachers.alignment),
    ("04-weights", "教师软分组与加权平均", "仿体算例", ("组内权重之和均为 1", "加权均值图中的蓝线表示总体均值"),9,13.5,2,teachers.weighting),
    ("05-targets", "共享目标与两组正偏差", "仿体算例", ("两组偏差方向相反", "保留正值后，两组目标内积为零"),6,18,0,None),
    ("06-projection", "学生投影与正交约束", "六次训练更新", ("按图计算平方余弦，再对有效配对求均值", "每张图有三对分支，每批四张图"),6,12,5,student.projections),
    ("07-update", "联合损失与反向传播", "六次训练更新", ("五项均使用实际训练权重", "全局梯度范数上限为 5"),6,12,5,student.updates),
    ("08-input", "从采集视野到模型输入", "仿体单图", ("每格显示区域内的 RGB 均值", "直方图依次统计红、绿、蓝三个通道"),3,6,0,student.preprocess),
    ("09-classifier", "学生特征提取与分类输出", "仿体单图", ("五层响应分别按本层峰值归一化", "教师和蒸馏投影均已移除"),7,10.5,6,student.classify),
    ("10-evaluation", "校准阈值与逐图配对评估", "双教师消融 · M0 至 M3", ("校准集和评估集按患者隔离", "阈值由校准集确定，误报按图像计数"),4,10,3,evaluation),
]


def build():
    verify()
    chapters=[]
    for i,(slug,title,scope,footer,count,seconds,index,draw) in enumerate(CHAPTERS):
        chapters.append({"id":i,"name":slug,"title":title,"file":slug+".svg","states":count,"seconds":seconds})
        if not draw:
            for suffix in ("", "-mobile"):
                file = f"{slug}{suffix}.svg"
                poster(etree.parse(HERE/file).getroot(), HERE/"stills"/file)
            continue
        for compact in (False,True):
            p=Plate(i,title,scope,footer,"。".join(footer)+"。",count,seconds,index,compact)
            draw(p)
            p.finish(slug)
        print(slug,seconds,"seconds")
    (HERE/"chapters.json").write_text(json.dumps(chapters,ensure_ascii=False,indent=2)+"\n",
                                     encoding="utf-8",newline="\n")


if __name__=="__main__":
    build()
