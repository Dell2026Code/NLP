# -*- coding: utf-8 -*-
"""
Streamlit 交互演示界面（可选加分项）。

启动：
  pip install streamlit
  streamlit run app.py

功能：
  1. 文本分析：输入任意中文文本，实时显示情感判断（词典 / SVM / BERT）与实体抽取结果
  2. 数据概览：词云、情感分布、实体类型统计（复用 src.visualize）
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# 无论从哪里启动，都以项目根为工作目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))

try:
    import streamlit as st  # noqa: E402
except ImportError:
    sys.stderr.write(
        "未安装 streamlit，请先执行: pip install streamlit -i "
        "https://pypi.tuna.tsinghua.edu.cn/simple\n"
        "然后运行: streamlit run app.py\n")
    sys.exit(1)

from src.ner.rule_ner import RuleNER  # noqa: E402
from src.sentiment.lexicon import LexiconSentiment  # noqa: E402

st.set_page_config(page_title="中文情感分析与信息抽取系统", layout="wide")
st.title("🧠 中文文本情感分析与信息抽取系统")
st.caption("基于预训练模型的中文 NLP 系统 · 课程设计演示")


# ---------------------------------------------------------------------------
# 模型加载（缓存）
# ---------------------------------------------------------------------------
@st.cache_resource
def load_lexicon():
    return LexiconSentiment()


@st.cache_resource
def load_rule_ner():
    return RuleNER()


@st.cache_resource
def load_svm():
    from src.sentiment.tfidf_svm import TfidfSVM
    path = os.path.join("outputs", "models", "tfidf_svm.joblib")
    if os.path.exists(path):
        return TfidfSVM.load(path)
    return None


@st.cache_resource
def load_bert():
    from src.sentiment.bert_sentiment import BertSentiment
    path = os.path.join("outputs", "models", "bert_sentiment")
    if os.path.isdir(path):
        return BertSentiment().load(path)
    return None


# ---------------------------------------------------------------------------
# 侧边栏：模型选择
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ 模型配置")
senti_method = st.sidebar.selectbox(
    "情感分析模型",
    ["情感词典（Baseline）", "TF-IDF + SVM（Baseline）", "BERT 微调（进阶）"],
)
use_ner = st.sidebar.checkbox("启用实体识别（规则版）", value=True)


# ---------------------------------------------------------------------------
# 主区：文本分析
# ---------------------------------------------------------------------------
st.subheader("📝 文本分析")
text = st.text_area("输入一段中文文本：",
                    "这家餐厅味道不错，但上菜太慢。2023年春节前我在北京的一家华为门店体验了新手机。",
                    height=100)

if st.button("开始分析", type="primary"):
    if not text.strip():
        st.warning("请输入文本")
    else:
        col1, col2 = st.columns(2)

        # 情感分析
        with col1:
            st.markdown("### 情感分析")
            try:
                if "词典" in senti_method:
                    label, score = load_lexicon().predict(text)
                    st.success(f"**结果：{label}**（分数 {score:.3f}）")
                elif "SVM" in senti_method:
                    svm = load_svm()
                    if svm is None:
                        st.info("SVM 模型未训练。请先运行 `python main.py` 生成模型，"
                                "或切换为词典方案。")
                    else:
                        pred = svm.predict(text)
                        st.success(f"**结果：{pred}**")
                else:
                    bert = load_bert()
                    if bert is None:
                        st.info("BERT 模型未训练。请先运行 "
                                "`python -m src.sentiment.bert_sentiment --train ...`。")
                    else:
                        st.success(f"**结果：{bert.predict(text)}**")
            except Exception as e:  # noqa: BLE001
                st.error(f"情感分析失败：{e}")

        # 实体识别
        with col2:
            st.markdown("### 实体识别")
            if use_ner:
                try:
                    ner = load_rule_ner()
                    result = ner.extract(text)
                    if result:
                        cn = {"PER": "人名", "LOC": "地名", "ORG": "机构名",
                              "PRO": "产品名", "TIM": "时间"}
                        for t, items in result.items():
                            for name, s, e in items:
                                st.write(f"**{cn.get(t, t)}**：`{name}`（位置 {s}-{e}）")
                    else:
                        st.info("未识别到实体")
                except Exception as e:  # noqa: BLE001
                    st.error(f"实体识别失败：{e}")
            else:
                st.info("已关闭")


# ---------------------------------------------------------------------------
# 数据概览
# ---------------------------------------------------------------------------
st.subheader("📊 数据概览")
sent_path = os.path.join("data", "sample", "sentiment_sample.jsonl")
ner_path = os.path.join("data", "sample", "ner_sample.jsonl")

if st.button("生成数据统计图"):
    try:
        from src.visualize import (load_jsonl, plot_wordcloud,
                                   plot_sentiment_distribution,
                                   plot_entity_statistics, find_chinese_font,
                                   _setup_matplotlib)
        font = find_chinese_font()
        _setup_matplotlib(font)
        rows = load_jsonl(sent_path)
        ner_rows = load_jsonl(ner_path)
        c1, c2 = st.columns(2)
        with c1:
            st.image(plot_wordcloud([r["text"] for r in rows], font),
                     caption="词云")
            st.image(plot_sentiment_distribution(rows), caption="情感分布")
        with c2:
            st.image(plot_entity_statistics(ner_rows), caption="实体类型统计")
    except Exception as e:  # noqa: BLE001
        st.error(f"生成图表失败：{e}")
