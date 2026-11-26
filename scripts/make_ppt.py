# -*- coding: utf-8 -*-
"""
生成课程设计答辩 PPT：基于预训练模型的中文文本情感分析与信息抽取系统。

运行：
  python scripts/make_ppt.py
输出：
  答辩PPT.pptx（项目根目录）
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

# ---------------------------------------------------------------------------
# 主题色
PRIMARY = RGBColor(0x1E, 0x3A, 0x8A)     # 深蓝
ACCENT = RGBColor(0x3B, 0x82, 0xF6)      # 亮蓝
DARK = RGBColor(0x1F, 0x29, 0x37)        # 近黑
GRAY = RGBColor(0x6B, 0x72, 0x80)        # 灰
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF0, 0xF4, 0xF8)       # 浅底
FONT = "Microsoft YaHei"

SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)
FIG = os.path.join("outputs", "figures")


def new_pres() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def add_slide(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])  # 空白版式


def add_rect(slide, x, y, w, h, color, line=None):
    from pptx.enum.shapes import MSO_SHAPE
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    return shp


def add_text(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, wrap=True):
    """lines: [(text, size, bold, color)] 或 [(text, size, bold, color, space_after)]"""
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    first = True
    for item in lines:
        text, size, bold, color = item[:4]
        space_after = item[4] if len(item) > 4 else 6
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return box


def add_header(slide, title: str, subtitle: str = ""):
    """顶部标题条"""
    add_rect(slide, 0, 0, SLIDE_W, Inches(1.0), PRIMARY)
    add_rect(slide, 0, Inches(1.0), SLIDE_W, Inches(0.06), ACCENT)
    add_text(slide, Inches(0.5), Inches(0.16), Inches(12.3), Inches(0.7),
             [(title, 26, True, WHITE)])
    if subtitle:
        add_text(slide, Inches(0.5), Inches(0.62), Inches(12.3), Inches(0.4),
                 [(subtitle, 12, False, RGBColor(0xBF, 0xDB, 0xFE))])


def add_footer(slide, page: int):
    add_text(slide, Inches(12.2), Inches(7.05), Inches(1.0), Inches(0.35),
             [(str(page), 10, False, GRAY)], align=PP_ALIGN.RIGHT)


def add_table(slide, x, y, w, rows, cols, data, col_widths=None,
              header_bg=PRIMARY, font_size=14, row_h=0.42):
    """data: list[list[str]]，首行为表头。"""
    shape = slide.shapes.add_table(rows, cols, x, y, w, Inches(row_h * rows))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = cw
    for r in range(rows):
        tbl.rows[r].height = Inches(row_h)
        for c in range(cols):
            cell = tbl.cell(r, c)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.text = str(data[r][c])
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.CENTER
            run = para.runs[0]
            run.font.name = FONT
            run.font.size = Pt(font_size)
            if r == 0:
                run.font.bold = True
                run.font.color.rgb = WHITE
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_bg
            else:
                run.font.color.rgb = DARK
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT
    return shape


# ---------------------------------------------------------------------------
# 页面内容
# ---------------------------------------------------------------------------
def slide_cover(prs):
    s = add_slide(prs)
    add_rect(s, 0, 0, SLIDE_W, SLIDE_H, PRIMARY)
    add_rect(s, 0, Inches(4.6), SLIDE_W, Inches(0.08), ACCENT)
    add_text(s, Inches(1.0), Inches(2.1), Inches(11.3), Inches(1.4),
             [("基于预训练模型的中文文本情感分析", 40, True, WHITE),
              ("与信息抽取系统", 40, True, WHITE)],
             align=PP_ALIGN.CENTER)
    add_text(s, Inches(1.0), Inches(3.6), Inches(11.3), Inches(0.6),
             [("—— 课程设计答辩 ——", 20, False, RGBColor(0xBF, 0xDB, 0xFE))],
             align=PP_ALIGN.CENTER)
    add_text(s, Inches(1.0), Inches(5.0), Inches(11.3), Inches(1.4),
             [("答辩人：郭健翔　学号：542413320609", 16, False, WHITE),
              ("课程：自然语言处理", 14, False, RGBColor(0xBF, 0xDB, 0xFE))],
             align=PP_ALIGN.CENTER)


def slide_overview(prs, page):
    s = add_slide(prs)
    add_header(s, "一、项目概述", "面向中文评论数据的 NLP 综合系统")
    add_text(s, Inches(0.6), Inches(1.4), Inches(12.1), Inches(1.2),
             [("目标：构建一套完整的中文文本 NLP 系统，实现情感分析与信息抽取两大任务，"
               "并完成传统方法与预训练模型的对比实验与可视化展示。", 16, False, DARK)])
    add_text(s, Inches(0.6), Inches(2.5), Inches(12.1), Inches(0.5),
             [("两大核心任务", 18, True, PRIMARY)])
    add_table(s, Inches(0.6), Inches(3.0), Inches(12.1), 3, 2,
              [["任务", "说明"],
               ["情感分析", "判断文本情感倾向，输出 正面 / 负面 / 中性 三分类"],
               ["信息抽取（NER）", "识别文本中的 人名(PER) / 地名(LOC) / 机构(ORG) / 产品(PRO) / 时间(TIM) 五类实体"]],
              col_widths=[Inches(2.6), Inches(9.5)], font_size=14, row_h=0.55)
    add_text(s, Inches(0.6), Inches(5.3), Inches(12.1), Inches(0.5),
             [("交付内容：可运行系统（传统+预训练双方案）、数据集、实验报告、前后端 Web 演示", 14, False, GRAY)])
    add_footer(s, page)


def slide_arch(prs, page):
    s = add_slide(prs)
    add_header(s, "二、系统架构", "数据流：输入 → 预处理 → 双方案分析 → 可视化 → 评估")
    steps = [
        ("① 文本预处理", "jieba 分词 / 去噪 / 标准化"),
        ("② 情感分析", "词典打分 · TF-IDF+SVM · BERT"),
        ("③ 实体识别", "规则+jieba · HanLP · BERT+CRF"),
        ("④ 可视化", "词云 / 分布 / 实体统计 / 混淆矩阵"),
        ("⑤ 前后端系统", "Flask REST API + 原生前端"),
    ]
    x = Inches(0.6)
    w = Inches(2.35)
    for i, (t, d) in enumerate(steps):
        add_rect(s, x, Inches(2.0), w, Inches(1.5), PRIMARY if i % 2 == 0 else ACCENT)
        add_text(s, x, Inches(2.15), w, Inches(0.5),
                 [(t, 16, True, WHITE)], align=PP_ALIGN.CENTER)
        add_text(s, x, Inches(2.7), w, Inches(0.8),
                 [(d, 10, False, WHITE)], align=PP_ALIGN.CENTER)
        if i < len(steps) - 1:
            add_text(s, x + w, Inches(2.35), Inches(0.35), Inches(0.5),
                     [("→", 22, True, ACCENT)], align=PP_ALIGN.CENTER)
        x += w + Inches(0.4)
    add_text(s, Inches(0.6), Inches(4.2), Inches(12.1), Inches(0.5),
             [("技术栈：", 16, True, PRIMARY)], )
    add_text(s, Inches(0.6), Inches(4.7), Inches(12.1), Inches(1.6),
             [("· 后端：Python 3.11 + Flask（模型懒加载 + 进程内缓存）", 14, False, DARK),
              ("· 前端：HTML5 / CSS3 / 原生 JavaScript（fetch 调用 REST API）", 14, False, DARK),
              ("· 算法：jieba / scikit-learn / matplotlib / WordCloud；进阶：transformers / HanLP", 14, False, DARK),
              ("· 数据：ChnSentiCorp 7765 条 + CLUENER2020 10940 条 + 自建示例数据", 14, False, DARK)])
    add_footer(s, page)


def slide_method(prs, page):
    s = add_slide(prs)
    add_header(s, "三、方法设计", "传统方法（Baseline） vs 预训练模型（进阶）")
    add_table(s, Inches(0.6), Inches(1.5), Inches(12.1), 5, 3,
              [["模块", "基础方案（Baseline）", "进阶方案（预训练）"],
               ["分词", "jieba", "HanLP"],
               ["情感分析", "① 情感词典打分（无监督）　② TF-IDF + 线性 SVM", "BERT（bert-base-chinese）微调"],
               ["实体识别", "规则 + jieba 词性标注", "HanLP / BERT + CRF"],
               ["评估", "准确率 / 宏平均 F1 / 混淆矩阵 / 错误分析", "同左"]],
              col_widths=[Inches(2.2), Inches(5.5), Inches(4.4)],
              font_size=13, row_h=0.62)
    add_text(s, Inches(0.6), Inches(5.0), Inches(12.1), Inches(1.6),
             [("对比原则：所有模型在相同测试集上评估，统一指标；词典法无需标注（冷启动），", 14, False, DARK),
              ("机器学习与预训练模型依赖标注数据，验证不同方法在中文文本上的效果差异。", 14, False, DARK)])
    add_footer(s, page)


def slide_data(prs, page):
    s = add_slide(prs)
    add_header(s, "四、数据集", "统一 JSONL 格式，脚本自动下载")
    add_table(s, Inches(0.6), Inches(1.4), Inches(12.1), 4, 4,
              [["数据集", "规模", "用途", "来源"],
               ["ChnSentiCorp（酒店评论）", "7765 条", "情感分析（训练 6211 / 测试 1554）", "公开语料，自动下载"],
               ["CLUENER2020", "训练 9733 / 验证 1207", "实体识别评估", "CLUE 基准，自动下载"],
               ["自建示例数据", "情感 150 / NER 30", "离线开箱即跑 + 前端演示", "脚本生成"]],
              col_widths=[Inches(3.0), Inches(2.5), Inches(4.0), Inches(2.6)],
              font_size=13, row_h=0.55)
    add_text(s, Inches(0.6), Inches(4.1), Inches(12.1), Inches(0.5),
             [("统一数据格式：", 16, True, PRIMARY)])
    add_text(s, Inches(0.6), Inches(4.6), Inches(12.1), Inches(2.2),
             [("情感分析  {\"text\": \"这家餐厅味道不错，但上菜太慢\", \"label\": \"positive\"}", 13, False, DARK),
              ("实体识别  {\"text\": \"...\", \"label\": {\"PER\": [[\"张三\", 0, 3]], \"LOC\": [[\"北京\", 4, 6]], ...}}", 13, False, DARK),
              ("（半开区间 [start, end)，与 BIO 标注一致；CLUENER 闭区间已统一转换）", 11, False, GRAY)])
    add_footer(s, page)


def slide_result_sentiment(prs, page):
    s = add_slide(prs)
    add_header(s, "五、实验结果（一）：情感分析", "ChnSentiCorp 7765 条，训练 6211 / 测试 1554")
    add_table(s, Inches(0.6), Inches(1.5), Inches(8.0), 4, 3,
              [["方法", "准确率", "宏平均 F1"],
               ["情感词典（无监督）", "0.7162", "0.4835"],
               ["TF-IDF + SVM", "0.8912", "0.8727"],
               ["BERT 微调（进阶）", "0.8945", "0.8795"]],
              col_widths=[Inches(3.6), Inches(2.2), Inches(2.2)],
              font_size=15, row_h=0.55)
    add_text(s, Inches(0.6), Inches(4.0), Inches(8.0), Inches(1.4),
             [("分析：", 15, True, PRIMARY),
              ("· SVM 较词典准确率提升约 17.5 个百分点", 14, False, DARK),
              ("· BERT 准确率/F1 均超过 SVM（+0.0033 / +0.0068）", 14, False, DARK),
              ("· 三档递进：词典 < SVM < BERT，预训练优势得到验证", 14, False, DARK)])
    cm_path = os.path.join(FIG, "confusion_matrix.png")
    if os.path.exists(cm_path):
        s.shapes.add_picture(cm_path, Inches(9.0), Inches(1.5),
                             width=Inches(3.8))
        add_text(s, Inches(9.0), Inches(5.6), Inches(3.8), Inches(0.4),
                 [("SVM 混淆矩阵（示例数据）", 11, False, GRAY)],
                 align=PP_ALIGN.CENTER)
    add_footer(s, page)


def slide_result_ner(prs, page):
    s = add_slide(prs)
    add_header(s, "五、实验结果（二）：实体识别", "规则 + jieba 词性，CLUENER 验证集 1207 条")
    add_table(s, Inches(0.6), Inches(1.5), Inches(8.4), 7, 4,
              [["实体类型", "精确率", "召回率", "F1"],
               ["人名 PER", "0.2699", "0.5914", "0.3706"],
               ["地名 LOC", "0.1965", "0.3282", "0.2458"],
               ["机构 ORG", "0.3793", "0.0738", "0.1236"],
               ["产品 PRO", "0.0952", "0.0467", "0.0626"],
               ["时间 TIM", "—（CLUENER 无该类标注）", "—", "—"],
               ["整体", "0.2010", "0.2295", "0.2143"]],
              col_widths=[Inches(2.8), Inches(1.8), Inches(1.8), Inches(2.0)],
              font_size=14, row_h=0.5)
    add_text(s, Inches(0.6), Inches(5.3), Inches(8.4), Inches(1.4),
             [("分析：", 15, True, PRIMARY),
              ("· 人名 / 地名召回率较高（jieba 词性较敏感）", 14, False, DARK),
              ("· 机构 / 产品多为复合词，规则难穷举，F1 偏低", 14, False, DARK),
              ("· 自建示例数据含时间类，TIM F1 = 0.6857（演示良好）", 14, False, DARK)])
    ent_path = os.path.join(FIG, "entity_statistics.png")
    if os.path.exists(ent_path):
        s.shapes.add_picture(ent_path, Inches(9.3), Inches(1.5),
                             width=Inches(3.4))
        add_text(s, Inches(9.3), Inches(5.6), Inches(3.4), Inches(0.4),
                 [("实体类型统计", 11, False, GRAY)], align=PP_ALIGN.CENTER)
    add_footer(s, page)


def slide_visual(prs, page):
    s = add_slide(prs)
    add_header(s, "六、可视化", "词云 / 情感分布 / 实体统计")
    imgs = [("wordcloud.png", "评论词云"),
            ("sentiment_distribution.png", "情感分布"),
            ("entity_statistics.png", "实体类型统计")]
    x = Inches(0.6)
    for fname, cap in imgs:
        p = os.path.join(FIG, fname)
        if os.path.exists(p):
            s.shapes.add_picture(p, x, Inches(1.6), width=Inches(4.0))
            add_text(s, x, Inches(5.9), Inches(4.0), Inches(0.4),
                     [(cap, 12, True, GRAY)], align=PP_ALIGN.CENTER)
        x += Inches(4.25)
    add_text(s, Inches(0.6), Inches(6.5), Inches(12.1), Inches(0.5),
             [("图表均由 matplotlib + WordCloud 自动生成，前端页面实时展示", 12, False, GRAY)])
    add_footer(s, page)


def slide_web(prs, page):
    s = add_slide(prs)
    add_header(s, "七、前后端 Web 系统", "Flask REST API + 原生前端页面")
    add_text(s, Inches(0.6), Inches(1.4), Inches(12.1), Inches(0.5),
             [("启动：python -m web.backend.server　→　浏览器访问 http://127.0.0.1:5000", 15, True, PRIMARY)])
    add_table(s, Inches(0.6), Inches(2.1), Inches(12.1), 5, 2,
              [["功能", "说明"],
               ["文本分析", "输入任意中文，选择模型（词典 / SVM / BERT），实时返回情感结果"],
               ["实体标注", "原文彩色高亮：人名蓝 / 地名绿 / 机构紫 / 产品橙 / 时间灰 + 实体明细表"],
               ["数据概览", "词云、情感分布、实体统计图表"],
               ["模型对比", "自动读取 result_summary.json 渲染对比表"]],
              col_widths=[Inches(2.6), Inches(9.5)], font_size=14, row_h=0.55)
    add_text(s, Inches(0.6), Inches(5.2), Inches(12.1), Inches(1.6),
             [("后端接口：POST /api/analyze（文本分析）· GET /api/statistics（图表）· GET /api/models（对比）", 13, False, DARK),
              ("架构：浏览器（原生 JS） ⇄ JSON ⇄ Flask（services 复用 src 算法模块，模型懒加载缓存）", 13, False, DARK),
              ("（答辩演示时打开浏览器现场展示完整界面）", 12, False, GRAY)])
    add_footer(s, page)


def slide_error(prs, page):
    s = add_slide(prs)
    add_header(s, "八、错误分析", "人工抽查错误样本归纳规律")
    add_table(s, Inches(0.6), Inches(1.4), Inches(12.1), 4, 3,
              [["方法", "主要错误模式", "典型样例"],
               ["情感词典", "网络新词未收录；否定/转折结构处理局限；隐含情感难识别", "“全程无尿点” 判为中性"],
               ["TF-IDF+SVM", "长文本多观点只能给单一标签；领域词汇迁移差；中性样本稀疏", "“环境旧但床单干净” 判为负面"],
               ["规则 NER", "实体边界漂移；复合机构名识别不全；纯中文产品名漏检", "只抽出“华为”而非“华为公司”"]],
              col_widths=[Inches(2.4), Inches(5.4), Inches(4.3)],
              font_size=13, row_h=0.95)
    add_text(s, Inches(0.6), Inches(5.2), Inches(12.1), Inches(1.4),
             [("对策：扩充情感词典（接入大连理工情感本体库）；引入预训练模型捕捉语义；", 14, False, DARK),
              ("NER 改用 BERT+CRF 序列标注；增加中性样本与领域数据。", 14, False, DARK)])
    add_footer(s, page)


def slide_conclusion(prs, page):
    s = add_slide(prs)
    add_header(s, "九、结论与展望", "")
    add_text(s, Inches(0.6), Inches(1.5), Inches(12.1), Inches(2.2),
             [("主要结论", 18, True, PRIMARY),
              ("1. 完整实现“预处理 → 情感分析 → 实体识别 → 可视化 → 评估”NLP 处理链路；", 14, False, DARK),
              ("2. 对比实验呈三档递进：无监督词典（F1 0.4835）< SVM（F1 0.8727）< BERT（F1 0.8795），验证标注数据与预训练模型的价值；", 14, False, DARK),
              ("3. 系统支持传统与预训练双方案、前后端 Web 演示，具备方法对比与可扩展性。", 14, False, DARK)])
    add_text(s, Inches(0.6), Inches(4.0), Inches(12.1), Inches(2.2),
             [("未来展望", 18, True, PRIMARY),
              ("1. 运行 BERT+CRF 序列标注，将规则 NER（F1 0.2143）升级为预训练方案；", 14, False, DARK),
              ("2. 接入公开情感词典扩充词表，提升词典法覆盖度；", 14, False, DARK),
              ("3. 情感分析细化：方面级/多标签情感，解决褒贬混合长文本问题；", 14, False, DARK),
              ("4. 工程化：Redis 缓存、模型热更新、Docker 部署，支持多用户并发。", 14, False, DARK)])
    add_footer(s, page)


def main() -> None:
    prs = new_pres()
    slide_cover(prs)
    slide_overview(prs, 2)
    slide_arch(prs, 3)
    slide_method(prs, 4)
    slide_data(prs, 5)
    slide_result_sentiment(prs, 6)
    slide_result_ner(prs, 7)
    slide_visual(prs, 8)
    slide_web(prs, 9)
    slide_error(prs, 10)
    slide_conclusion(prs, 11)
    out = "答辩PPT.pptx"
    prs.save(out)
    print(f"PPT 已生成: {os.path.abspath(out)}（共 {len(prs.slides.__iter__.__self__._sldIdLst)} 页）")


if __name__ == "__main__":
    main()
