#!/usr/bin/env python3
"""生成期中汇报 PPT（8 页正文 + 附录）。

设计约定：每页正文即上台要说的句子，标题是一句结论。
运行：venv_openvla/bin/python scripts/make_midterm_ppt.py
"""
import json
import re
from lxml import etree

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import (XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION,
                              XL_TICK_LABEL_POSITION, XL_TICK_MARK)
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

# ---------------------------------------------------------------- 设计常量
FONT = "Microsoft YaHei"
ACCENT = RGBColor(0x1D, 0x4E, 0xD8)
INK = RGBColor(0x10, 0x18, 0x28)
BODY = RGBColor(0x34, 0x40, 0x54)
MUT = RGBColor(0x66, 0x70, 0x85)
FAINT = RGBColor(0x98, 0xA2, 0xB3)
LINE = RGBColor(0xE4, 0xE7, 0xEC)
TINT = RGBColor(0xF9, 0xFA, 0xFB)
TINT2 = RGBColor(0xF2, 0xF4, 0xF7)
BLUE_TINT = RGBColor(0xEF, 0xF4, 0xFF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

W, H = 13.333, 7.5
ML = 0.95          # 左边距
CW = 11.43         # 内容宽度


# ---------------------------------------------------------------- 基础工具
def set_run_font(run, size, bold=False, color=BODY, name=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
    ea.set("typeface", name)


def text(slide, l, t, w, h, content, size=14, bold=False, color=BODY,
         line=1.3, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, after=0):
    """content 可以是字符串（用 \\n 分段）或列表；**…** 表示加粗强调。"""
    box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = content.split("\n") if isinstance(content, str) else content
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line
        p.space_after = Pt(after)
        for j, seg in enumerate(re.split(r"\*\*(.+?)\*\*", ln)):
            if not seg:
                continue
            r = p.add_run()
            r.text = seg
            emph = j % 2 == 1
            set_run_font(r, size, bold or emph, ACCENT if emph else color)
    return box


def rect(slide, l, t, w, h, fill=None, line_color=None, radius=None, line_w=0.75):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(l), Inches(t), Inches(w), Inches(h))
    if radius:
        sh.adjustments[0] = radius
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line_color is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(line_w)
    sh.shadow.inherit = False
    style = sh._element.find(qn("p:style"))
    if style is not None:            # 去掉主题自带的阴影/描边
        sh._element.remove(style)
    if sh.has_text_frame:
        sh.text_frame.word_wrap = True
    return sh


def hline(slide, l, t, w, color=LINE, weight=0.01):
    rect(slide, l, t, w, weight, fill=color)


PAGE = [1]          # 封面算第 1 页；后续每调用一次 frame 自增


def frame(slide, eyebrow, headline):
    """正文页统一的页眉页脚：左侧是章节，右下是页码。"""
    PAGE[0] += 1
    page = PAGE[0]
    text(slide, ML, 0.52, CW, 0.28, eyebrow, 10.5, True, ACCENT)
    text(slide, ML, 0.86, CW, 0.62, headline, 26, True, INK, line=1.12)
    hline(slide, ML, 1.62, CW, LINE, 0.012)
    text(slide, ML, 7.03, 7.0, 0.25, "机器学习课程大作业（B 类） · 期中汇报", 9.5, False, FAINT)
    text(slide, 11.38, 7.03, 1.0, 0.25, f"{page:02d}", 10, False, FAINT, align=PP_ALIGN.RIGHT)


def notes(slide, body, timing):
    slide.notes_slide.notes_text_frame.text = f"【{timing}】\n{body}"


# ---------------------------------------------------------------- 表格（线条式）
def draw_table(slide, left, top, col_w, headers, rows, header_h=0.42,
               row_h=0.6, size=11.5, header_size=10.5, highlight=None):
    total = sum(col_w)
    x = left
    for cw, hd in zip(col_w, headers):
        text(slide, x, top + 0.08, cw - 0.12, header_h - 0.1, hd,
             header_size, True, MUT)
        x += cw
    hline(slide, left, top + header_h, total, LINE, 0.012)
    y = top + header_h
    for i, row in enumerate(rows):
        if highlight is not None and i == highlight:
            rect(slide, left, y, total, row_h, fill=BLUE_TINT)
        x = left
        for cw, cell in zip(col_w, row):
            bold = highlight is not None and i == highlight
            text(slide, x, y, cw - 0.12, row_h, cell, size, bold,
                 INK if bold else BODY, anchor=MSO_ANCHOR.MIDDLE)
            x += cw
        y += row_h
        hline(slide, left, y, total, LINE, 0.008)
    return y


def chart_flat(chart):
    """去掉图表外框与底色（LibreOffice 默认会画一个灰框）。"""
    from pptx.oxml import parse_xml
    from pptx.oxml.ns import nsdecls
    cs = chart._chartSpace
    old = cs.find(qn("c:spPr"))
    if old is not None:
        cs.remove(old)
    sp = parse_xml("<c:spPr %s><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>" % nsdecls("c", "a"))
    cs.insert(list(cs).index(cs.find(qn("c:chart"))) + 1, sp)


def set_tick_skip(chart, n):
    cat_ax = chart._chartSpace.find(qn("c:chart")).find(qn("c:plotArea")).find(qn("c:catAx"))
    if cat_ax is None:
        return
    el = etree.SubElement(cat_ax, qn("c:tickLblSkip"))
    el.set("val", str(n))


# ---------------------------------------------------------------- 数据
LOSS = json.load(open("/tmp/loss.json")) if __import__("os").path.exists("/tmp/loss.json") else None
if LOSS is None:
    import collections
    _loss = collections.defaultdict(list)
    for line in open("results/train/train_log.txt", errors="ignore"):
        m = re.search(r"\[train\] step (\d+) loss ([\d.]+)", line)
        if m:
            _loss[int(m.group(1))].append(float(m.group(2)))
    xs = sorted(s for s in _loss if s % 10 == 0)
    LOSS = {"steps": xs, "loss": [round(sum(_loss[s]) / len(_loss[s]), 3) for s in xs]}

prs = Presentation()
prs.slide_width = Inches(W)
prs.slide_height = Inches(H)
blank = prs.slide_layouts[6]

# ================================================================ 01 封面
s = prs.slides.add_slide(blank)
rect(s, 0, 0, 0.16, H, fill=ACCENT)
text(s, 1.25, 1.28, 11.4, 0.3, "机器学习课程大作业（B 类）  ·  期中汇报", 12.5, True, ACCENT)
text(s, 1.25, 1.95, 10.6, 2.1, "OpenVLA-7B 轻量微调\n与 SimplerEnv 闭环评测", 44, True, INK, line=1.12)
text(s, 1.25, 4.32, 9.9, 0.9,
     "从 BridgeData V2 任务子集筛选，到 LoRA 微调，再到仿真环境中的定量评测与归因",
     14.5, False, MUT, line=1.5)
hline(s, 1.25, 5.55, 4.4, LINE, 0.015)
text(s, 1.25, 5.82, 10.5, 0.6, "组员　胥昊天 · 曹奕伦 · 徐厚泽 · 彭泽宇 · 刘翔", 12, False, MUT)
text(s, 1.25, 6.18, 6.0, 0.4, "2026 年 10 月 26 日", 11.5, False, FAINT)
notes(s, "开场一句话：用 LoRA 微调 OpenVLA-7B，并在 SimplerEnv 上做闭环评测。"
         "强调这是 B 类工程实践，评价重点是链路可复现、结论有证据。", "0:15")

# ================================================================ 02 任务理解
s = prs.slides.add_slide(blank)
frame(s, "01 / 任务理解", "要回答的不是“能不能跑通”，而是“分是从哪来的”")

cols = [
    ("问题",
     "OpenVLA 在真机数据上预训练。搬到仿真渲染里，夹爪一直张着不动，成功率基本是 0。"),
    ("目标",
     "搭一条能重跑的链路：筛数据 → LoRA 微调 → 固定规则评测 → 找出分数从哪来。"),
    ("边界（B 类）",
     "不要求 Final 一定赢 Base。要求流程真实、结果可复核、失败能解释。"),
]
for i, (head, body_txt) in enumerate(cols):
    x = ML + i * 3.96
    text(s, x, 2.02, 3.51, 0.3, head, 11, True, ACCENT)
    rect(s, x, 2.40, 0.5, 0.022, fill=ACCENT)
    text(s, x, 2.62, 3.51, 2.3, body_txt, 14.5, False, BODY, line=1.65)

rect(s, ML, 5.30, CW, 0.92, fill=TINT, line_color=LINE, radius=0.08)
text(s, ML + 0.28, 5.44, 10.9, 0.65,
     "两个评测任务　**T1**  put the spoon on the towel　｜　**T2**  put eggplant into yellow basket",
     11.5, False, MUT, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "先说问题：OpenVLA 是真实机器人数据预训练的，不可能每次上真机评测，所以用 SimplerEnv 复刻 WidowX 场景。"
         "但真实相机图像和仿真渲染图像长得不一样，模型直接搬过去，夹爪一直张着，成功率基本是 0。"
         "所以我们要回答的不是能不能跑通，而是分从哪来。B 类不要求 Final 一定赢 Base，要求流程真实、可复核、失败能解释。",
      "0:45")

# ================================================================ 03 分工
s = prs.slides.add_slide(blank)
frame(s, "02 / 组队与分工", "5 个人，按“交付物”切")

rows = [
    ("胥昊天", "26213050409", "项目统筹；环境与数据管线；LoRA 训练与最终评测", "训练脚本、最终结果、报告"),
    ("曹奕伦", "26113050003", "BridgeData 筛选与 RLDS 构建；训练日志与验证 loss", "RLDS 数据集、val loss 分析"),
    ("徐厚泽", "26113050327", "SimplerEnv 评测脚本；初始状态清单；逐 episode 汇总", "评测脚本、episodes.csv"),
    ("彭泽宇", "26213050317", "视频采集；代表性 episode 与失败原因", "40 条评测视频、案例分析"),
    ("刘翔", "26113050287", "环境部署；模型与文献调研；复现文档、报告校对", "环境文档、报告校对"),
]
draw_table(s, ML, 1.92, [1.15, 1.75, 5.25, 3.28],
           ["成员", "学号", "负责模块", "交付物"], rows,
           header_h=0.42, row_h=0.6, size=11, header_size=10.5)

text(s, ML, 5.62, CW, 0.32, "协作三点", 11, True, ACCENT)
text(s, ML, 5.98, CW, 0.9,
     "所有东西放在一个 GitHub 仓库，避免“本地结果对不上”；评测用的初始状态和参数全部进 git；两个模型分开跑，不并发。",
     14, False, BODY, line=1.55)
notes(s, "分工按交付物讲，不逐条念名字：每个人对应仓库里能查到的东西。"
         "协作就三点——单仓同源、配置进 git、两个模型独立进程串行跑。", "0:25")

# ================================================================ 04 技术方案
s = prs.slides.add_slide(blank)
frame(s, "03 / 技术方案", "一条链路，五段都能单独重跑")

stages = [
    ("01", "数据筛选", "BridgeData V2 · WidowX"),
    ("02", "RLDS 构建", "按整条轨迹切分"),
    ("03", "LoRA 微调", "rank 32 · all-linear"),
    ("04", "闭环评测", "固定初始状态"),
    ("05", "结果分析", "逐 episode + 视频"),
]
card_w, gap, card_h = 2.05, 0.27, 1.62
for i, (num, title, desc) in enumerate(stages):
    x = ML + i * (card_w + gap)
    rect(s, x, 2.02, card_w, card_h, fill=TINT, line_color=LINE, radius=0.06)
    text(s, x + 0.2, 2.20, card_w - 0.4, 0.25, num, 10, True, ACCENT)
    text(s, x + 0.2, 2.52, card_w - 0.4, 0.35, title, 14.5, True, INK)
    text(s, x + 0.2, 2.98, card_w - 0.35, 0.65, desc, 10.5, False, MUT, line=1.35)
    if i < len(stages) - 1:
        text(s, x + card_w + 0.045, 2.66, 0.22, 0.3, "→", 15, False, FAINT)

text(s, ML, 4.35, CW, 1.9,
     ["先用 BridgeData 筛出跟我们任务相关的轨迹，整理成训练格式，再 LoRA 微调，然后到仿真里评测，最后逐条看视频分析。",
      "这五段每一段都有脚本，可以单独重跑；最后只发布一个 **484 MB** 的 LoRA 权重，不存 **15 GB** 的完整模型。"],
     16, False, BODY, line=1.6, after=10)
notes(s, "用这条链路串起全场，后面两页分别展开数据/训练和评测/结果。"
         "强调每段都有脚本、可单独重跑；Final 只发 484MB adapter。", "0:40")

# ================================================================ 05 数据与训练
s = prs.slides.add_slide(blank)
frame(s, "04 / 数据与训练", "数据只留任务相关的，参数只更新 1.45%")

stats = [("1,584", "任务相关轨迹"), ("3,168", "原始文件 · 362 MB"),
         ("78", "held-out 验证轨迹"), ("1.45%", "可训练参数占比")]
for i, (big, small) in enumerate(stats):
    x = ML + (i % 2) * 3.0
    y = 1.95 + (i // 2) * 1.12
    rect(s, x, y, 2.82, 1.0, fill=TINT2, radius=0.06)
    text(s, x + 0.22, y + 0.16, 2.4, 0.45, big, 25, True, INK)
    text(s, x + 0.22, y + 0.63, 2.45, 0.25, small, 10, False, MUT)

text(s, ML, 4.42, 6.0, 2.1,
     ["一条轨迹 = 机器人做一次完整任务的录像，平均 34 帧；四类任务，每类最多 400 条。",
      "训练 / 验证按整条轨迹切，不会有相邻帧跨 split。",
      "训练：3000 步，等效 batch 8，学习率 5e-4，单卡 5090 约 48 分钟；loss 13.4 → 3.0，验证 loss 3.17。"],
     13.5, False, BODY, line=1.5, after=8)

# 右侧：loss 曲线 + 数据样本
chart_data = CategoryChartData()
LOSS_STEPS = LOSS["steps"][::5]
LOSS_VALS = LOSS["loss"][::5]
chart_data.categories = [str(s_) for s_ in LOSS_STEPS]
chart_data.add_series("train loss", LOSS_VALS)
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(7.28), Inches(1.82),
                        Inches(5.1), Inches(2.55), chart_data)
ch = gf.chart
ch.has_title = False
ch.has_legend = False
ch.font.size = Pt(9)
ch.font.name = FONT
ch.font.color.rgb = MUT
plot = ch.plots[0]
plot.has_smooth = False
line = plot.series[0].format.line
line.color.rgb = ACCENT
line.width = Pt(1.75)
va = ch.value_axis
va.has_major_gridlines = False
va.maximum_scale = 14
va.minimum_scale = 0
va.format.line.color.rgb = LINE
va.tick_labels.font.size = Pt(9)
va.tick_labels.font.color.rgb = FAINT
ca = ch.category_axis
ca.format.line.color.rgb = LINE
ca.tick_labels.font.size = Pt(9)
ca.tick_labels.font.color.rgb = FAINT
ca.tick_label_position = XL_TICK_LABEL_POSITION.NONE
ca.major_tick_mark = XL_TICK_MARK.NONE
va.major_tick_mark = XL_TICK_MARK.NONE
chart_flat(ch)
text(s, 7.28, 4.42, 5.1, 0.25, "训练 loss：0 → 3000 步（每 10 步记录该步 4 个 micro-batch 的均值）", 9, False, FAINT)

s.shapes.add_picture("report/images/data_sample.png", Inches(7.28), Inches(4.95), Inches(1.5), Inches(1.5))
text(s, 8.98, 5.02, 3.4, 0.3, "episode 150 · frame 0", 10.5, True, INK)
text(s, 8.98, 5.32, 3.4, 0.6, "instruction = “put eggplant on plate”", 10, False, MUT, line=1.4)
text(s, 8.98, 5.92, 3.4, 0.5, "主视角 image_0 · 256×256 · 5 fps", 9.5, False, FAINT, line=1.4)
notes(s, "两个数字：1584 条任务相关轨迹、1.45% 可训练参数。一条轨迹就是一次完整任务录像，平均 34 帧。"
         "训练 3000 步、约 48 分钟，loss 从 13.4 降到 3.0，验证 loss 3.17。", "0:50")

# ================================================================ 06 评测规则与结果
s = prs.slides.add_slide(blank)
frame(s, "05 / 评测规则与结果", "评测规则与结果")

protocol = [
    ("固定初始状态", "object id 0–9，Base / Final 同一批"),
    ("成功判定", "直接读环境原生 info[“success”]"),
    ("输入预处理", "两边都用高斯模糊 σ=1.5"),
    ("运行方式", "独立进程、固定 GPU 0 串行"),
]
chip_w = 2.72
for i, (title, desc) in enumerate(protocol):
    x = ML + i * (chip_w + 0.18)
    rect(s, x, 1.88, chip_w, 0.82, fill=TINT, line_color=LINE, radius=0.08)
    text(s, x + 0.16, 1.98, chip_w - 0.3, 0.24, title, 10.5, True, INK)
    text(s, x + 0.16, 2.26, chip_w - 0.28, 0.38, desc, 9.5, False, MUT, line=1.3)

rows = [
    ("Base", "2 / 10", "2 / 10", "20.0"),
    ("Final（LoRA r=32）", "1 / 10", "5 / 10", "30.0"),
    ("Δ（Final − Base）", "− 10 pp", "+ 30 pp", "+ 10.0"),
]
draw_table(s, ML, 3.05, [1.85, 1.4, 1.4, 1.35],
           ["模型", "T1 放勺子", "T2 放茄子", "B-SimplerScore"], rows,
           header_h=0.42, row_h=0.58, size=11.5, header_size=10.5, highlight=2)

text(s, ML, 5.42, 5.9, 1.3,
     ["**B-SimplerScore** = 两个任务成功率的平均分。",
      "每任务 10 次、单种子 —— 只当**初步信号**，不当稳定提升来讲。"],
     13, False, BODY, line=1.5, after=6)

ch_data = CategoryChartData()
ch_data.categories = ["T1 放勺子", "T2 放茄子"]
ch_data.add_series("Base", (20, 20))
ch_data.add_series("Final（LoRA）", (10, 50))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(6.95), Inches(2.95),
                        Inches(5.4), Inches(3.55), ch_data)
ch = gf.chart
ch.has_title = False
ch.font.size = Pt(10)
ch.font.name = FONT
ch.font.color.rgb = MUT
chart_flat(ch)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
ch.value_axis.has_major_gridlines = False
ch.value_axis.maximum_scale = 60
ch.value_axis.minimum_scale = 0
ch.value_axis.tick_labels.font.size = Pt(9)
ch.value_axis.tick_labels.font.color.rgb = FAINT
ch.value_axis.format.line.color.rgb = LINE
ch.category_axis.format.line.color.rgb = LINE
ch.category_axis.tick_labels.font.size = Pt(10)
ch.category_axis.tick_labels.font.color.rgb = MUT
colors = [RGBColor(0x98, 0xA2, 0xB3), ACCENT]
for i, ser in enumerate(ch.plots[0].series):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = colors[i]
ch.plots[0].has_data_labels = True
dl = ch.plots[0].data_labels
dl.number_format = '0"%"'
dl.number_format_is_linked = False
dl.font.size = Pt(11)
dl.font.bold = True
dl.font.color.rgb = INK
dl.position = XL_LABEL_POSITION.OUTSIDE_END
notes(s, "先讲规则再讲结果：固定 10 个初始状态、严格读 success、两边同一套预处理、分开跑。"
         "结果 Base 20.0，Final 30.0：T2 +30pp，T1 −10pp。主动说明每任务 10 次、单种子，只当初步信号；"
         "Final 在 T2 上的成功步数更短，最快 16 步。", "1:00")

# ================================================================ 07 关键发现
s = prs.slides.add_slide(blank)
frame(s, "06 / 关键发现", "先排除接口问题，再谈模型能力")

findings = [
    ("01", "接口是对的",
     "拿真实轨迹的图像和指令，按评测流程喂给模型，再和人的动作比。第 0 帧：人 −0.0028 / −0.0025 / −0.0141，"
     "模型 −0.0029 / −0.0024 / −0.0140；夹爪都是张开。往哪走、夹不夹，都对得上。"),
    ("02", "主因是图像域差异",
     "真实相机拍的偏模糊，仿真渲染更锐利。只给输入加 σ=1.5 模糊、环境一点不动："
     "夹爪从一直张着变成会闭合，Base **0→20**，Final **0→30**。"),
    ("03", "顺带修掉一个 prompt bug",
     "社区适配器漏了 OpenVLA 的训练模板 “In: What action should the robot take to …? Out:”。"
     "补上后 40 个 episode 全部重跑，旧结果归档、不参与结论。"),
]
y = 1.92
for i, (num, title, body_txt) in enumerate(findings):
    text(s, ML, y + 0.02, 0.6, 0.3, num, 14, True, ACCENT)
    text(s, ML + 0.72, y, 10.6, 0.32, title, 15.5, True, INK)
    text(s, ML + 0.72, y + 0.40, 10.55, 1.15, body_txt, 13.5, False, BODY, line=1.55)
    y += 1.62
    if i < 2:
        hline(s, ML, y - 0.2, CW, LINE, 0.008)

notes(s, "全场重点，放慢。第一步排除接口：真实帧对照，预测和人的动作差在小数点后第四位，夹爪开闭一致，"
         "说明图像处理、prompt、动作解码、反归一化都对。第二步：问题在图像，真实图模糊、仿真图锐利；"
         "只加输入模糊，行为就变了，这是域差异的直接证据。第三步：顺带发现社区适配器漏了 prompt 模板，补上后全部重跑。",
      "1:35")

# ================================================================ 08 进度与小结
s = prs.slides.add_slide(blank)
frame(s, "07 / 进度与小结", "主线已打通，接下来补统计与解释")

text(s, ML, 1.92, 5.4, 0.3, "已完成", 11, True, ACCENT)
rect(s, ML, 2.28, 0.5, 0.022, fill=ACCENT)
text(s, ML, 2.48, 5.35, 1.9,
     ["•  全链路脚本化：数据 → RLDS → LoRA → 闭环评测",
      "•  40 个正式 episode + 逐帧视频 + 逐 episode CSV",
      "•  prompt 模板 bug 定位、修正并整体重跑",
      "•  三组消融都没拉起 T1；四个环境坑写进 README"],
     11.5, False, BODY, line=1.45, after=5)

text(s, 6.75, 1.92, 5.6, 0.3, "下一步", 11, True, ACCENT)
rect(s, 6.75, 2.28, 0.5, 0.022, fill=ACCENT)
text(s, 6.75, 2.48, 5.6, 1.9,
     ["•  扩大初始状态与随机种子，给出置信区间",
      "•  失败 episode 分类：接近 / 抓取 / 放置 / 指令",
      "•  尝试渲染域随机化，进一步验证域差异",
      "•  完成最终报告与一键复现文档"],
     11.5, False, BODY, line=1.45, after=5)

# 时间轴
tl_y = 4.62
hline(s, ML, tl_y, CW, LINE, 0.012)
marks = [("10.20", "当前", ACCENT), ("10.26", "期中汇报", ACCENT),
         ("11 月中", "补充实验", FAINT), ("期末", "最终提交", FAINT)]
for i, (date, label, color) in enumerate(marks):
    x = ML + i * 3.55
    rect(s, x, tl_y - 0.055, 0.11, 0.11, fill=color, radius=0.5)
    text(s, x, tl_y + 0.14, 2.0, 0.22, date, 10.5, True, color)
    text(s, x, tl_y + 0.38, 2.0, 0.22, label, 9.5, False, FAINT)

# 三句话
summaries = [("链路通", "任何数字都能回到原始记录"), ("有证据", "先排除接口，再归因图像"),
             ("待补强", "样本小，结论保持保守")]
for i, (head, desc) in enumerate(summaries):
    x = ML + i * 3.85
    rect(s, x, 5.42, 3.65, 0.78, fill=TINT, line_color=LINE, radius=0.08)
    text(s, x + 0.2, 5.52, 3.3, 0.28, head, 12.5, True, INK)
    text(s, x + 0.2, 5.84, 3.3, 0.25, desc, 9.5, False, MUT)

text(s, ML, 6.32, CW, 0.35,
     "谢谢，请老师和同学提问。", 15, True, INK)
text(s, ML, 6.66, CW, 0.25,
     "代码 github.com/xht03/2026ML　｜　adapter Release v1.0-lora", 9.5, False, FAINT)
notes(s, "已完成讲交付物，下一步讲期末前的统计与解释；时间轴只作节奏参考。"
         "三句话收尾，把提问时间留给老师和同学。", "0:45")

# ================================================================ 附录分隔
s = prs.slides.add_slide(blank)
PAGE[0] += 1
text(s, ML, 2.55, 4.0, 0.3, "附录", 11, True, ACCENT)
text(s, ML, 2.95, 10.0, 0.7, "备用页：完整结果、消融与复现信息", 30, True, INK)
text(s, ML, 3.85, 9.0, 0.4, "回答提问时使用，不占用主线时间。", 13, False, MUT)
text(s, 11.38, 7.03, 1.0, 0.25, f"{PAGE[0]:02d}", 10, False, FAINT, align=PP_ALIGN.RIGHT)

# ================================================================ 附录 A
s = prs.slides.add_slide(blank)
frame(s, "附录 A", "完整结果矩阵：sharp / blur × dev / formal")
rows = [
    ("sharp（不加模糊）", "Base", "formal", "0 / 10", "0 / 10"),
    ("sharp（不加模糊）", "Final", "formal", "0 / 10", "0 / 10"),
    ("blur σ=1.5", "Base", "formal", "2 / 10", "2 / 10"),
    ("blur σ=1.5", "Final", "formal", "1 / 10", "5 / 10"),
    ("blur σ=1.5", "Base", "dev（10–12）", "1 / 3", "1 / 3"),
    ("blur σ=1.5", "Final", "dev（10–12）", "1 / 3", "0 / 3"),
]
draw_table(s, ML, 1.95, [2.9, 1.8, 2.2, 2.2, 2.3],
           ["输入预处理", "模型", "split", "T1", "T2"], rows,
           header_h=0.42, row_h=0.52, size=12, header_size=10.5)
text(s, ML, 5.65, CW, 0.9,
     ["•  sigma 只在开发状态 10–12 上选择，正式状态 0–9 从未参与调参。",
      "•  sharp 组为 40 个正式 episode 的归档结果；blur 组为最终结论所用结果。"],
     12, False, MUT, line=1.5, after=4)

# ================================================================ 附录 B
s = prs.slides.add_slide(blank)
frame(s, "附录 B", "三组消融：都没能把 T1 拉起来")
rows = [
    ("训练步数", "3000 → 8000 步", "val loss 3.17 → 3.67", "训练更低、验证更高 → 过拟合"),
    ("T1 数据清洗", "400 条 → 188 条严格“勺子→毛巾”", "正式 T1 0/10（原 1/10）", "dev 成功未复现，小样本波动"),
    ("图像增强", "image_aug=True 再训一次", "dev 1/6，与原 Final 持平", "无增益，仅作负向消融"),
]
draw_table(s, ML, 1.95, [1.9, 3.6, 3.0, 2.95],
           ["实验", "设置", "结果", "结论"], rows,
           header_h=0.42, row_h=0.62, size=11.5, header_size=10.5)
text(s, ML, 4.95, CW, 1.2,
     "判断：T1 的瓶颈不是“训练不够”或“数据太脏”，继续加步数、清洗数据、加增强都不是直接解法；"
     "更可能还是真实图像与仿真渲染之间的域差异，以及任务本身的操作精度要求。",
     13, False, BODY, line=1.55)

# ================================================================ 附录 C 工程坑
s = prs.slides.add_slide(blank)
frame(s, "附录 C", "工程落地：真正花时间的是兼容性")
rows = [
    ("5090 上无法训练", "sm_120 不被 torch 2.3.1 支持", "改用 torch 2.7.1 + cu128"),
    ("加载模型即报错", "OpenVLA 强制 flash_attention_2", "适配器改用 sdpa；单卡 FSDP 置 fsdp_size=-1"),
    ("仿真渲染黑屏", "SAPIEN 找不到 Vulkan ICD", "显式指定 NVIDIA ICD 路径"),
    ("动作与首帧错位", "官方 transform 会删首帧，LeRobot 数据无该帧", "注册 bridge_subset transform"),
    ("多卡 CUDA 状态冲突", "共享 GPU 上的进程互相影响", "固定 GPU 0，评测串行执行"),
]
draw_table(s, ML, 1.95, [2.45, 4.75, 4.2],
           ["现象", "原因", "处理"], rows,
           header_h=0.42, row_h=0.62, size=11.5, header_size=10.5)
text(s, ML, 5.68, CW, 0.5, "这些坑都写进了 README 的环境与复现章节——换一台机器照着重装，能复现同一套结果。",
     12.5, False, MUT, line=1.5)

# ================================================================ 附录 D 复现
s = prs.slides.add_slide(blank)
frame(s, "附录 D", "复现信息")
items = [
    ("代码仓库", "github.com/xht03/2026ML"),
    ("Final adapter", "Release v1.0-lora（约 484 MB）"),
    ("基础模型", "openvla/openvla-7b"),
    ("关键版本", "Python 3.10 · torch 2.7.1+cu128 · transformers 4.40.1 · SAPIEN 2.2.2"),
    ("结果文件", "results/results.csv · episodes.csv · videos/ · train/ · analysis/"),
    ("报告", "report/REPORT.pdf（6 页）"),
]
y = 2.0
for k, v in items:
    text(s, ML, y, 1.9, 0.3, k, 11, True, MUT)
    text(s, ML + 2.1, y, 9.2, 0.3, v, 12, False, BODY)
    y += 0.52
    hline(s, ML, y - 0.14, CW, LINE, 0.008)

prs.save("report/MIDTERM.pptx")
print("saved report/MIDTERM.pptx, slides =", len(prs.slides._sldIdLst))
