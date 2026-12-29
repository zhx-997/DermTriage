from .plate import BLUE, TEAL, RUST, COLORS, MODELS, WHITE, SUB, FAINT, ICE, PALE, INK, blend, decimal
from .records import COMMON, MEANS, Q, TRACE, WEIGHTS, Z


def sampling(p):
    p.panel(0).heading("按病灶归集图像", "12 张 · 10 个病灶")
    counts = [int(k) for k,n in TRACE["photos_per_lesion_histogram"].items() for _ in range(n)]
    for j, count in enumerate(counts):
        x, y = 14+100*(j%5), 72+94*(j//5)
        p.rect(x,y,82,79,PALE,6,FAINT)
        for k in reversed(range(count)):
            x0 = x+18+k*8-(count-1)*4
            y0 = y+11-k*5+(count-1)*3
            p.rect(x0,y0,46,34,WHITE,3,TEAL if count==2 else BLUE,1.6)
            p.dot(x0+23,y0+17,7,blend(WHITE,TEAL if count==2 else BLUE,.64))
        p.text(x+41,y+61,f"{count} 张",18,SUB)
    p.text(257,270,"按照片数归类展示",18,SUB)
    p.panel(1).heading("固定参照集", "种子 42")
    for j in range(6):
        x = 12+83*j
        p.rect(x,84,72,70,PALE,6,FAINT)
        p.text(x+36,119,f"a{j+1}",24,SUB,bold=True)
    p.arrow(257,168,257,205,moving=True)
    p.chip(19,210,475,"3 个冻结教师分别编码",BLUE,True,43)
    p.text(257,285,"每个教师缓存 6 × 768 个特征值",21,INK,bold=True)
    for i in range(6):
        p.panel(0,i)
        p.text(256,309,"8 个病灶各 1 张，2 个病灶各 2 张",22,BLUE,bold=True)
        p.panel(1,i)
        for j in range(i+1):
            x = 12+83*j
            p.rect(x,84,72,70,p.gradient(BLUE),6)
            p.text(x+36,119,f"a{j+1}",24,WHITE,bold=True)
        p.rect(12+83*i,162,72,5,TEAL,2,cls="accent")
        p.text(258,313,f"参照位置 {i+1} / 6",18,TEAL,bold=True)


def encoders(p):
    p.panel(0).heading("同一张仿体图", "固定输入")
    p.chip(9,129,113,"RGB",BLUE,True,52)
    p.text(66,202,"224 × 224",18,SUB)
    p.rule(122,155,157,155,BLUE,2)
    p.rule(157,94,157,256,BLUE,2)
    for i,(title,col) in enumerate(zip(MODELS,COLORS)):
        y = 94+81*i
        p.dot(157,y,3.1,BLUE)
        p.arrow(157,y,194,y,col,moving=True)
        p.chip(201,y-24,226,title,col,False,48)
        p.text(474,y,"768 维",18,col,bold=True)
    p.text(257,313,"冻结参数，保留特征提取器",20,SUB)
    p.panel(1).heading("教师特征的响应强度", "每 32 维一段")
    for i in range(3):
        y=96+82*i
        p.rule(48,y+27,496,y+27)
        p.text(24,y+2,f"T{i+1}",17,COLORS[i],bold=True)
        row = TRACE["teachers"][i]["rms_per_32"]
        for j,entry in enumerate(row):
            h=52*entry/max(row)
            p.rect(52+18.5*j,y+27-h,13,h,blend(WHITE,COLORS[i],.2))
    p.text(258,315,"各行独立按峰值归一化",19,SUB)
    for phase in range(3):
        p.panel(0,phase)
        p.chip(201,70+81*phase,226,MODELS[phase],COLORS[phase],True,48)
        p.panel(1,phase)
        row=TRACE["teachers"][phase]["rms_per_32"]
        y=96+82*phase
        with p.sweep():
            for j,entry in enumerate(row):
                h=52*entry/max(row)
                p.rect(52+18.5*j,y+27-h,13,h,p.gradient(COLORS[phase]))
        p.rect(40,y-34,466,66,"none",5,COLORS[phase],1.7,"accent")


def alignment(p):
    p.panel(0).heading("余弦相似度", "同一组参照图")
    p.panel(1).heading("中心化与 L2 归一化", "逐教师计算")
    for side in (0,1):
        p.panel(side)
        for j in range(6):
            p.text(80+76*j,78,f"a{j+1}",18,SUB,bold=True)
        for i,teacher in enumerate(TRACE["teachers"]):
            y=99+57*i
            p.text(17,y+23,f"T{i+1}",18,COLORS[i],bold=True)
            values = teacher["cosines"] if side==0 else Z[i]
            for j,val in enumerate(values):
                x = 46+76*j
                base = BLUE if val>=0 else RUST
                p.rect(x,y,69,45,blend(WHITE,base,abs(val)*.58+.06),4)
                p.text(x+34.5,y+22,decimal(val),18,INK,bold=True,limit=65)
    for phase in range(6):
        for side in (0,1):
            p.panel(side,phase)
            p.rect(42+76*phase,95,77,167,"none",5,BLUE,2.4)
            p.rect(48+76*phase,267,65,4,BLUE,1,cls="accent")
        p.panel(0,phase)
        p.text(257,305,f"第 {phase+1} 列对应参照图 a{phase+1}",22,BLUE,bold=True)
        p.panel(1,phase)
        p.text(257,305,"归一化后每行的 L2 范数为 1",20,SUB)


def route(p):
    p.panel(0).heading("分配系数", "每位教师合计 1")
    for i,(name,color) in enumerate(zip(MODELS,COLORS)):
        p.text(8,82+88*i,name,20,color,"left",True,195)
        p.text(8,115+88*i,f"{Q[i,0]:.1f}   /   {Q[i,1]:.1f}",19,SUB,"left")
    top=[76,164,252]
    ends=[59,222]
    ribbon=46
    for k in range(2):
        h=sum(Q[:,k])*ribbon
        p.rect(458,ends[k],8,h,TEAL if k==0 else RUST)
        p.text(490,ends[k]+h/2,f"G{k+1}",19,TEAL if k==0 else RUST,bold=True)
    # The bands have equal mass per teacher. Normalize only at the receiving end.
    for i,k in ((0,1),(2,0),(1,1),(1,0),(0,0),(2,1)):
        origin=top[i]+sum(Q[i,:k])*ribbon
        target=ends[k]+sum(Q[:i,k])*ribbon
        h=ribbon*Q[i,k]
        col=COLORS[i]
        curve=f"M211 {origin} C312 {origin} 356 {target} 458 {target} v{h} C356 {target+h} 312 {origin+h} 211 {origin+h} Z"
        p.path(curve,blend(WHITE,col,.52),col,.6)
        center=f"M211 {origin+h/2} C312 {origin+h/2} 356 {target+h/2} 458 {target+h/2}"
        p.path(center,color=col,width=2)
        p.path(center,color=WHITE,width=2.7,cls="travel")
    for i in range(3):
        p.rect(201,top[i],10,ribbon,COLORS[i])
    p.panel(1).heading("归一化组内权重", "每组合计 100%")
    for group in (0,1):
        start=58+141*group
        c=TEAL if group==0 else RUST
        p.text(12,start+17,f"第 {group+1} 组",21,c,"left",True)
        p.text(492,start+17,f"分母 {Q[:,group].sum():.1f}",18,SUB,"right")
        for i,weight in enumerate(WEIGHTS[:,group]):
            y=start+43+30*i
            p.text(29,y+7,f"T{i+1}",17,COLORS[i],bold=True)
            p.rect(58,y,326,16,ICE,2)
            p.rect(58,y,326*weight,16,p.gradient(COLORS[i]),2)
            p.text(488,y+7,f"{weight:.2%}",19,COLORS[i],"right",True)
    for i in range(3):
        p.panel(0,i)
        p.rect(2,top[i]-14,195,75,"none",6,COLORS[i],1.7,"accent")
        p.panel(1,i)
        for k in (0,1):
            p.rect(5,94+141*k+30*i,496,29,"none",5,COLORS[i],1.5)


def contributions(p):
    p.panel(0).heading("计算共享目标", "6 个位置")
    p.rule(315,64,315,241,SUB)
    for i in range(3):
        p.text(12,91+57*i,MODELS[i],20,COLORS[i],"left",True,195)
    p.rule(7,251,507,251)
    p.text(12,287,"总体均值",21,BLUE,"left",True)
    p.panel(1).heading("两组的加权均值", "列内权重固定")
    for phase in range(6):
        p.panel(0,phase)
        for i,val in enumerate([*Z[:,phase],COMMON[phase]]):
            y=91+57*i if i<3 else 287
            p.rect(min(315,315+145*val),y-10,abs(145*val),20,p.gradient(COLORS[i] if i<3 else BLUE),2)
            p.text(504,y,decimal(val,4),20,INK,"right",True)
        p.panel(1,phase)
        p.chip(8,65,495,f"参照图 a{phase+1}    ·    共享目标 {decimal(COMMON[phase],4)}",BLUE,True)
        for k in (0,1):
            y=150+104*k
            group=TEAL if k==0 else RUST
            p.text(8,y,f"第 {k+1} 组",19,group,"left",True)
            p.text(505,y,decimal(MEANS[k,phase],4),23,group,"right",True)
            base=248
            p.rule(105,y,388,y,FAINT,2)
            p.rule(base,y-21,base,y+21,SUB)
            x=base+222*MEANS[k,phase]
            p.rect(min(x,base),y-8,abs(x-base),16,p.gradient(group))
            mark=base+222*COMMON[phase]
            p.rule(mark,y-22,mark,y+22,BLUE,3)
            p.dot(mark,y-22,4,BLUE)
            p.text(248,y+38,"9 : 8 : 1" if k==0 else "1 : 2 : 9",18,SUB,bold=True)


def weighting(p):
    p.section(0,3)
    route(p)
    p.section(3,6)
    contributions(p)
