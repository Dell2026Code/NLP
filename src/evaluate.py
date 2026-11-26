# -*- coding: utf-8 -*-
"""
统一评估与对比实验模块。

功能：
  - 汇总各模型评估结果（情感：词典 / TF-IDF+SVM / BERT；NER：规则 / HanLP / BERT+CRF）
  - 生成对比表格（Markdown + JSON）
  - 错误案例分析汇总（供实验报告引用）
  - 输出 outputs/report/comparison.md

用法：
  python -m src.evaluate --report-dir outputs/report
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

REPORT_DIR = os.path.join("outputs", "report")

SENTIMENT_MODEL_NAMES = {
    "lexicon": "情感词典（Baseline 1）",
    "tfidf_svm": "TF-IDF + SVM（Baseline 2）",
    "bert_sentiment": "BERT 微调（进阶）",
}
NER_MODEL_NAMES = {
    "rule_ner": "规则 + jieba 词性（Baseline）",
    "hanlp": "HanLP（进阶）",
    "bert_crf": "BERT + CRF（进阶）",
}
NER_TYPES = ["PER", "LOC", "ORG", "PRO", "TIM"]


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
def sentiment_table(results: dict) -> str:
    """生成情感分析对比表（Markdown）。"""
    lines = [
        "| 模型 | 准确率 | 宏平均F1 | 说明 |",
        "|------|-------:|--------:|------|",
    ]
    for key, name in SENTIMENT_MODEL_NAMES.items():
        r = results.get(key)
        if not r:
            continue
        note = "无监督词典打分" if key == "lexicon" else \
               ("传统机器学习" if key == "tfidf_svm" else "预训练模型微调")
        lines.append(f"| {name} | {r.get('accuracy', 0):.4f} | "
                     f"{r.get('macro_f1', 0):.4f} | {note} |")
    return "\n".join(lines)


def ner_table(results: dict) -> str:
    """生成 NER 对比表（Markdown）。"""
    lines = [
        "| 模型 | 类型 | 精确率 | 召回率 | F1 |",
        "|------|------|-------:|-------:|----:|",
    ]
    for key, name in NER_MODEL_NAMES.items():
        r = results.get(key)
        if not r:
            continue
        if "overall" in r:
            o = r["overall"]
            lines.append(f"| {name} | 整体 | {o.get('precision', 0):.4f} | "
                         f"{o.get('recall', 0):.4f} | {o.get('f1', 0):.4f} |")
            for t in NER_TYPES:
                if t in r:
                    lines.append(f"| | {t} | {r[t]['precision']:.4f} | "
                                 f"{r[t]['recall']:.4f} | {r[t]['f1']:.4f} |")
        else:
            lines.append(f"| {name} | - | - | - | - |")
    return "\n".join(lines)


def error_analysis_text(results: dict) -> str:
    """汇总错误案例，生成错误分析段落（Markdown）。"""
    parts = []
    for key, name in SENTIMENT_MODEL_NAMES.items():
        r = results.get(key)
        errors = (r or {}).get("error_cases") or []
        if not errors:
            continue
        parts.append(f"**{name}**：错误 {len(errors)} 例（展示前 5 例）\n")
        for e in errors[:5]:
            parts.append(
                f"- 文本：`{e['text']}`｜真实：`{e['true']}`｜预测：`{e['pred']}`")
        parts.append("")
    return "\n".join(parts) if parts else "（无错误案例数据）"


# ---------------------------------------------------------------------------
def build_comparison(report_dir: str = REPORT_DIR) -> str:
    """读取 outputs/report 下各模型结果，生成对比 Markdown 并保存。"""
    sentiment, ner = {}, {}
    # 情感模型结果文件
    for key, fname in [("lexicon", "lexicon_result.json"),
                       ("tfidf_svm", "tfidf_svm_result.json"),
                       ("bert_sentiment", "bert_sentiment_result.json")]:
        p = os.path.join(report_dir, fname)
        if os.path.exists(p):
            sentiment[key] = load_json(p)
    # NER 模型结果文件
    for key, fname in [("rule_ner", "rule_ner_result.json"),
                       ("hanlp", "hanlp_ner_result.json"),
                       ("bert_crf", "bert_crf_result.json")]:
        p = os.path.join(report_dir, fname)
        if os.path.exists(p):
            ner[key] = load_json(p)

    doc = []
    doc.append("# 模型对比实验结果\n")
    if sentiment:
        doc.append("## 一、情感分析对比\n")
        doc.append(sentiment_table(sentiment))
        doc.append("\n## 二、错误案例分析\n")
        doc.append(error_analysis_text(sentiment))
    if ner:
        doc.append("\n## 三、实体识别对比\n")
        doc.append(ner_table(ner))
    doc.append("\n> 说明：本文件由 `src/evaluate.py` 自动生成，"
               "供实验报告引用。\n")

    os.makedirs(report_dir, exist_ok=True)
    out = os.path.join(report_dir, "comparison.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(doc))
    print("\n".join(doc))
    print(f"\n对比报告已保存: {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="评估汇总与对比实验")
    parser.add_argument("--report-dir", default=REPORT_DIR,
                        help="存放各模型评估结果 JSON 的目录")
    args = parser.parse_args()
    build_comparison(args.report_dir)


if __name__ == "__main__":
    main()
