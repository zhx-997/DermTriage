import math

import numpy as np
from PIL import Image

from .plate import BLUE, TEAL, RUST, PURPLE, RED, COLORS, WHITE, SUB, FAINT, ICE, PALE, INK, blend, decimal, heat
from .records import ROOT, LOSS_KEYS, SAMPLE, STEPS, TRACE


def projections(p):
    p.panel(0).heading("训练投影  960 → 18", "每批 4 张图")
    p.chip(7,65,497,"共享与分组分支的输出均值",BLUE,True)
    for j in range(6):
        p.text(157+j*60,127,f"a{j+1}",18,SUB)
    for i,name in enumerate(["共享  u₀","第 1 组  u₁","第 2 组  u₂"]):
        p.text(8,164+i*51,name,19,COLORS[i],"left",True,114)
    p.rect(137,310,21,14,"#e5ac89")
    p.text(173,316,"负值",17,SUB,"left")
    p.rect(314,310,21,14,"#8cb7e3")
    p.text(350,316,"正值",17,SUB,"left")
    p.panel(1).heading("同一张图的分支两两配对", "平方余弦均值")
    for i,(a,b) in enumerate([(0,1),(0,2),(1,2)]):
        y=94+59*i
        for x,k in [(9,a),(88,b)]:
            p.chip(x,y-19,58,["u₀","u₁","u₂"][k],COLORS[k])
        p.text(77,y,"·",24,SUB)
        p.rect(161,y-8,233,16,ICE,2)
    p.rule(10,252,501,252)
    for i,step in enumerate(STEPS):
        p.panel(0,i)
        for r,row in enumerate(step["mean_projection"]):
            for j,value in enumerate(row):
                color=BLUE if value>=0 else RUST
                x,y=157+60*j,164+51*r
                p.rect(x-28,y-21,56,43,blend(WHITE,color,.09+abs(value)*2.1),3)
                p.text(x,y,decimal(value,2),17,INK,bold=True,limit=54)
        p.panel(1,i)
        for k,item in enumerate(step["pairs"]):
            ratio=item["sum_cos2"]/item["count"]
            y=94+59*k
            p.rect(161,y-8,233*ratio,16,p.gradient(PURPLE),2)
            p.dot(161+233*ratio,y,4,PURPLE,cls="accent")
            p.text(502,y,decimal(ratio,4),21,PURPLE,"right",True)
        p.text(10,277,f"第 {i+1} 批  ·  12 个有效配对",21,INK,"left",True)
        p.text(10,316,"乘以 0.1 后的正交项",19,SUB,"left")
        p.text(502,309,decimal(step["weighted_losses"]["orthogonal"],5),28,BLUE,"right",True)


def updates(p):
    p.panel(0).heading("五项损失相加", "已乘权重")
    names = ["标签交叉熵","类别蒸馏","共享目标","分组目标","正交约束"]
    colors = [BLUE, PURPLE, TEAL, RUST, RED]
    for j,title in enumerate(names):
        y=80+44*j
        p.text(9,y,title,20,colors[j],"left",True)
        p.rect(147,y-9,242,18,PALE,2)
    p.rule(8,282,505,282)
    p.text(10,312,"本批总损失",21,INK,"left",True)
    p.panel(1).heading("总损失与梯度裁剪", "AdamW")
    for v in (0,2,4):
        y=197-v*27
        p.rule(61,y,488,y)
        p.text(44,y,str(v),18,SUB,"right")
    p.rule(270,74,270,206,FAINT,1.5)
    p.text(173,70,"第 1 轮",17,SUB)
    p.text(385,70,"第 2 轮",17,SUB)
    for i in range(6):
        p.text(93+71*i,215,str(i+1),17,SUB)
    p.text(504,215,"步",17,SUB,"right")
    p.text(9,254,"梯度范数",18,INK,"left",True)
    p.arrow(255,253,329,253,BLUE,moving=True)
    p.chip(8,284,220,"更新学生与投影层",BLUE,True,42)
    p.chip(285,284,220,"冻结三个教师",TEAL,False,42)
    for i,step in enumerate(STEPS):
        p.panel(0,i)
        for j,name in enumerate(LOSS_KEYS):
            value=step["weighted_losses"][name]
            y=80+44*j
            length=242*value/4
            p.rect(147,y-9,length,18,p.gradient(colors[j]),1)
            p.dot(147+length,y,3.2,colors[j])
            p.text(503,y,decimal(value,5),20,colors[j],"right",True)
        p.text(503,311,decimal(step["loss"],5),27,BLUE,"right",True)
        p.panel(1,i)
        for j in range(i+1):
            x,y = 93+71*j,197-27*STEPS[j]["loss"]
            if j:
                p.rule(x-71,197-27*STEPS[j-1]["loss"],x,y,BLUE,3.5)
            p.dot(x,y,6 if j==i else 4,RUST if j==i else BLUE)
        p.text(214,253,decimal(step["gradient_norm"],3),22,RUST,"right",True)
        p.text(353,253,decimal(step["clipped_norm"],3),22,TEAL,"left",True)


def input_tensor():
    with Image.open(ROOT / "docs/application/phantom.png") as img:
        rgb = np.asarray(img.convert("RGB").resize((224,224),Image.Resampling.BILINEAR),dtype=float)/255
    norm=(rgb-np.array([.485,.456,.406]))/np.array([.229,.224,.225])
    np.testing.assert_allclose(norm.mean((0,1)),TRACE["student"]["channel_means"],atol=3e-7)
    return rgb,norm


def preprocess(p):
    rgb, normalized = input_tensor()
    energy = rgb.reshape(14,16,14,16,3).mean((1,3))
    p.panel(0).heading("中央 22 × 22 mm 视野", "硅胶仿体")
    # These are block statistics on a regular grid, not an embedded raster.
    for r in range(14):
        for c in range(14):
            color = "#"+"".join(f"{v:02x}" for v in (energy[r,c]*255).round().astype(int))
            p.rect(16+17*c,72+17*r,16.7,16.7,color)
    p.text(387,91,"原图",19,SUB)
    p.text(387,124,"1024 × 1024",24,INK,bold=True)
    p.arrow(387,149,387,178,BLUE,moving=True)
    p.text(387,207,"双线性缩放",19,BLUE,bold=True)
    p.text(387,242,"224 × 224",27,INK,bold=True)
    p.text(387,292,"16 × 16 像素 / 格",17,SUB)
    p.panel(1).heading("按颜色通道标准化", "50,176 个像素")
    p.text(7,262,"平均像素值 ÷ 255",18,SUB,"left")
    p.text(499,262,"标准化后均值",18,SUB,"right")
    p.rule(159,269,348,269,FAINT)
    p.rule(5,236,503,236)
    for i,color in enumerate([RED,TEAL,BLUE]):
        p.panel(1,i)
        name="RGB"[i]
        p.chip(9,66,110,name+" 通道",color,True)
        p.text(310,85,("减 0.485，再除以 0.229","减 0.456，再除以 0.224",
                       "减 0.406，再除以 0.225")[i],20,INK,bold=True)
        histogram,_ = np.histogram(rgb[:,:,i],bins=32,range=(0.,1.))
        with p.sweep():
            for j,n in enumerate(histogram):
                h=84*n/histogram.max()
                p.rect(12+j*15.3,203-h,13,h,p.gradient(color))
        p.rule(10,204,502,204,SUB)
        for x,label in [(13,"0"),(262,"像素值分布"),(487,"255")]:
            p.text(x,218,label,16,SUB)
        p.text(87,302,decimal(rgb[:,:,i].mean(),4),26,color,bold=True)
        p.arrow(187,302,317,302,color,moving=True)
        p.text(430,302,decimal(normalized[:,:,i].mean(),4),26,color,bold=True)


def classify(p):
    features=SAMPLE["features"]
    net=TRACE["student"]
    p.panel(0).heading("MobileNetV3-Large", "仅学生网络")
    for i,f in enumerate(features):
        x=9+101*i
        p.text(x+43,89,f"{f['width']}²",21,SUB,bold=True)
        for r,row in enumerate(f["response"]):
            for c,value in enumerate(row):
                p.rect(x+12*c,118+12*r,12.1,12.1,heat(value))
        p.text(x+43,228,str(f["channels"]),20,SUB,bold=True)
    p.text(253,267,"上方为空间尺寸，下方为通道数",19,SUB)
    rms=net["pooled_rms_per_32"]
    for i in range(7):
        p.panel(0,i)
        if i<5:
            item=features[i]
            p.rect(4+101*i,112,95,96,"none",4,BLUE,3.3,"accent")
            label=f"{item['width']} × {item['width']} × {item['channels']}"
        else:
            label="7 × 7 × 960    →    960    →    2"
        p.chip(13,285,486,label,BLUE,True,44)
        p.panel(1,i)
        if i<5:
            p.heading("特征响应的空间分布",f"features[{item['index']}]")
            for r,row in enumerate(item["response"]):
                for c,value in enumerate(row):
                    p.rect(14+c*35,71+r*35,34.8,34.8,heat(value))
            p.rect(119,176,35,35,"none",1,INK,3.4)
            p.rect(122,179,29,29,"none",1,WHITE,1.4)
            p.text(386,100,"中心区域均方根",21,SUB,bold=True)
            p.text(386,139,"占本层峰值",19,SUB)
            p.text(386,195,f"{item['response'][3][3]}%",46,BLUE,bold=True)
            p.rule(289,238,490,238)
            size=item["width"]//7
            p.text(386,274,f"每格 {size} × {size} 个位置",20,INK,bold=True)
            continue
        p.heading("全局平均池化与二分类", "960 维")
        with p.sweep():
            for j,val in enumerate(rms):
                height=67*val/max(rms)
                p.rect(15+j*16.25,128-height,12,height,p.gradient(BLUE))
        p.text(258,152,"每 32 维计算一次均方根",18,SUB)
        p.rule(8,176,502,176)
        p.text(7,213,"非 MEL",19,INK,"left",True)
        p.text(7,258,"MEL",19,INK,"left",True)
        for j,value in enumerate(net["logits"]):
            p.text(207,213+45*j,decimal(value,4),23,INK,"right",True)
        p.arrow(226,238,297,238,BLUE,moving=True)
        p.text(263,213,"softmax",17,SUB)
        p.text(409,200,"MEL 分数",19,BLUE,bold=True)
        p.text(411,249,decimal(net["mel_score"],4),43,TEAL,bold=True)
        p.text(257,309,"仿体输出，未经临床校准" if i==6 else "池化后送入分类头",18,SUB)
        if i==6:
            p.rect(313,180,191,104,"none",7,TEAL,2.3,"accent")


def evaluation(p, evaluation, scores, flags):
    targets=math.ceil(.9*evaluation["calibration_mel"])
    p.panel(0).heading("在校准集选取阈值", "3,550 张图像")
    p.text(8,84,f"69 张 MEL 至少检出 {targets} 张",22,INK,"left",True)
    for j in range(69):
        col = j%23
        row = j//23
        p.dot(24+21*col,122+23*row,7,TEAL if j<targets else FAINT)
    p.text(253,201,"每个圆点表示一张校准集 MEL 图像",18,SUB)
    p.rule(9,226,500,226)
    p.text(10,257,"取满足要求的最高阈值",20,BLUE,"left",True)
    p.panel(1).heading("在评估集固定阈值", "206 名患者")
    p.text(8,79,"组别",19,SUB,"left")
    p.text(193,79,"检出 / 53",19,SUB)
    p.text(342,79,"误报",19,SUB)
    p.text(500,79,"AUROC",19,SUB,"right")
    for j,arm in enumerate(("M0","M1","M2","M3")):
        record=scores[arm]
        y=120+j*46
        p.text(17,y,arm,23,INK,"left",True)
        p.text(191,y,str(record["detected"]),22,BLUE,bold=True)
        p.text(342,y,f"{record['flagged']-record['detected']:,}",22,RUST,bold=True)
        p.text(498,y,decimal(record["auroc"],4),22,INK,"right",True)
    p.rule(7,285,503,285)
    for i,arm in enumerate(("M0","M1","M2","M3")):
        record=scores[arm]
        p.panel(0,i)
        p.chip(11,280,90,arm,BLUE,True,45)
        p.text(121,302,decimal(record["threshold"],8),25,BLUE,"left",True)
        p.arrow(347,303,474,303,BLUE,moving=True)
        p.panel(1,i)
        p.rect(6,100+46*i,501,40,"none",4,BLUE,2.4,"accent")
        if i:
            pair=flags[f"M{i-1}_to_M{i}"]["non_MEL"]
            caption=f"相对 M{i-1}，减少 {pair['start_only']} 张误报，新增 {pair['end_only']} 张"
        else:
            caption="M0 仅使用真实标签监督"
        p.text(255,313,caption,20,INK,bold=True,limit=494)
