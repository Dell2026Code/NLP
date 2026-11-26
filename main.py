# -*- coding: utf-8 -*-
"""
一键运行主流程：预处理 → 情感分析（词典/SVM）→ 实体识别（规则）→ 可视化 → 结果汇总。

默认使用内置示例数据（离线可跑通全部流程）；
如需使用下载的公开大数据集，可用 --data / --ner-data 指定路径。

用法：
  python main.py
  python main.py --data data/raw/processed/chnsenti_senti.jsonl \
                 --ner-data data/raw/processed/ner_cluener_dev.jsonl
  python main.py --no-viz     # 跳过可视化（无 matplotlib 时）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# 无论从哪里启动，都以项目根为工作目录（避免找不到 data/ 等路径）
os.chdir(os.path.dirname(os.path.abspath(__file__)))

OUT_REPORT = os.path.join("outputs", "report")


def step(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"【{title}】")
    print("=" * 70)


def run_preprocess_demo(texts: list[str]) -> None:
    """预处理演示：展示 5 条样例的清洗与分词结果。"""
    from src.preprocess import TextPreprocessor
    step("1. 文本预处理（分词 / 去噪 / 标准化）")
    tp = TextPreprocessor()
    for t in texts[:5]:
        clean = tp.process_text(t)
        words = tp.segment(clean)
        print(f"  原文: {t}")
        print(f"  清洗: {clean}")
        print(f"  分词: {' '.join(words)}")


def run_lexicon(data_path: str) -> dict:
    """情感词典 Baseline 评估。"""
    from src.sentiment.lexicon import LexiconSentiment
    step("2. 情感分析 Baseline ①：情感词典")
    model = LexiconSentiment()
    result = model.evaluate(data_path)
    print(f"  准确率: {result['accuracy']:.4f}   宏平均F1: {result['macro_f1']:.4f}")
    return {"accuracy": result["accuracy"], "macro_f1": result["macro_f1"],
            "error_cases": result["error_cases"]}


def run_svm(data_path: str) -> dict:
    """TF-IDF + SVM Baseline 评估（自动划分训练/测试）。"""
    from src.sentiment.tfidf_svm import TfidfSVM, load_jsonl, split_train_test
    step("3. 情感分析 Baseline ②：TF-IDF + SVM")
    rows = load_jsonl(data_path)
    train_rows, test_rows = split_train_test(rows, 0.8)
    model = TfidfSVM()
    model.fit(train_rows)
    result = model.evaluate(test_rows)
    print(f"  训练 {len(train_rows)} 条 / 测试 {len(test_rows)} 条")
    print(f"  准确率: {result['accuracy']:.4f}   宏平均F1: {result['macro_f1']:.4f}")
    os.makedirs(os.path.join("outputs", "models"), exist_ok=True)
    model.save(os.path.join("outputs", "models", "tfidf_svm.joblib"))
    return {"accuracy": result["accuracy"], "macro_f1": result["macro_f1"],
            "error_cases": result["error_cases"],
            "confusion_matrix": result["confusion_matrix"],
            "labels": sorted(set([r["label"] for r in test_rows]))}


def run_rule_ner(data_path: str) -> dict:
    """规则 + jieba 词性 NER 评估。"""
    from src.ner.rule_ner import RuleNER, _load_jsonl, ner_metrics
    step("4. 实体识别 Baseline：规则 + jieba 词性")
    rows = _load_jsonl(data_path)
    ner = RuleNER()
    result = ner_metrics(rows, ner)
    overall = result.get("overall", {})
    print(f"  样本 {len(rows)} 条   整体 P={overall.get('precision', 0):.4f} "
          f"R={overall.get('recall', 0):.4f} F1={overall.get('f1', 0):.4f}")
    for t in sorted(set(result) - {"model", "overall"}):
        r = result[t]
        print(f"    {t:4s} P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f}")
    return result


def run_visualization(data_path: str, ner_data_path: str,
                      sentiment_result: dict | None) -> list[str]:
    """可视化：词云、情感分布、实体统计、（可选）混淆矩阵。"""
    step("5. 结果可视化")
    from src.visualize import (plot_wordcloud, plot_sentiment_distribution,
                               plot_entity_statistics, plot_confusion_matrix,
                               load_jsonl, find_chinese_font, _setup_matplotlib)
    _setup_matplotlib(find_chinese_font())
    figures = []
    rows = load_jsonl(data_path)
    figures.append(plot_wordcloud([r["text"] for r in rows], find_chinese_font()))
    figures.append(plot_sentiment_distribution(rows))
    ner_rows = load_jsonl(ner_data_path)
    figures.append(plot_entity_statistics(ner_rows))
    if sentiment_result and sentiment_result.get("confusion_matrix"):
        figures.append(plot_confusion_matrix(
            sentiment_result["confusion_matrix"],
            sentiment_result.get("labels", [])))
    return figures


def write_summary(sentiment: dict, ner: dict, figures: list[str]) -> str:
    step("6. 结果汇总")
    os.makedirs(OUT_REPORT, exist_ok=True)
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sentiment": {k: v for k, v in sentiment.items()},
        "ner": {k: v for k, v in ner.items() if k != "model"},
        "figures": [os.path.normpath(f) for f in figures],
        "note": "实验报告与对比分析请见 docs/实验报告.md",
    }

    # BERT 属于进阶方案，由 scripts/eval_bert.py 单独评估并写入分文件结果。
    # 这里把已有结果并入汇总，否则重跑 main.py 会覆盖掉前端对比表里的 BERT 行。
    bert_path = os.path.join(OUT_REPORT, "bert_sentiment_result.json")
    if os.path.exists(bert_path):
        try:
            with open(bert_path, encoding="utf-8") as f:
                bert = json.load(f)
            summary["sentiment"]["bert_sentiment"] = {
                "accuracy": bert.get("accuracy"),
                "macro_f1": bert.get("macro_f1"),
                "n": bert.get("n"),
                "report": bert.get("report", ""),
                "error_cases": bert.get("error_cases", []),
            }
        except Exception as e:  # noqa: BLE001
            print(f"  [BERT 结果合并失败，跳过] {e}")
    path = os.path.join(OUT_REPORT, "result_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 另存各模型分文件结果（供 src/evaluate.py 生成对比报告 comparison.md）
    for key, value in sentiment.items():
        with open(os.path.join(OUT_REPORT, f"{key}_result.json"),
                  "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
    if ner:
        ner_copy = {k: v for k, v in ner.items() if k != "model"}
        with open(os.path.join(OUT_REPORT, "rule_ner_result.json"),
                  "w", encoding="utf-8") as f:
            json.dump(ner_copy, f, ensure_ascii=False, indent=2)

    # 控制台对比表
    print("\n  情感分析模型对比（宏平均 F1）:")
    for name, m in summary["sentiment"].items():
        print(f"    {name:12s} Accuracy={m.get('accuracy', 0):.4f}  "
              f"F1={m.get('macro_f1', 0):.4f}")
    print(f"\n  汇总文件已保存: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="中文情感分析与信息抽取系统 - 主流程")
    parser.add_argument("--data", default=os.path.join("data", "sample",
                                                       "sentiment_sample.jsonl"),
                        help="情感数据 JSONL（默认示例数据）")
    parser.add_argument("--ner-data", default=os.path.join("data", "sample",
                                                           "ner_sample.jsonl"),
                        help="NER 数据 JSONL（默认示例数据）")
    parser.add_argument("--no-viz", action="store_true",
                        help="跳过可视化步骤")
    args = parser.parse_args()

    # 1. 数据加载
    step("0. 数据加载")
    with open(args.data, encoding="utf-8") as f:
        sent_rows = [json.loads(l) for l in f if l.strip()]
    with open(args.ner_data, encoding="utf-8") as f:
        ner_rows = [json.loads(l) for l in f if l.strip()]
    print(f"  情感数据: {len(sent_rows)} 条 ({args.data})")
    print(f"  NER 数据: {len(ner_rows)} 条 ({args.ner_data})")

    run_preprocess_demo([r["text"] for r in sent_rows])

    sentiment_results = {}
    sentiment_results["lexicon"] = run_lexicon(args.data)
    sentiment_results["tfidf_svm"] = run_svm(args.data)

    ner_results = run_rule_ner(args.ner_data)

    figures = []
    if not args.no_viz:
        try:
            figures = run_visualization(args.data, args.ner_data,
                                        sentiment_results.get("tfidf_svm"))
        except Exception as e:  # noqa: BLE001
            print(f"  [可视化失败，跳过] {e}")

    write_summary(sentiment_results, ner_results, figures)

    step("完成")
    print("  进阶方案（BERT 微调 / HanLP / BERT+CRF）见 README 2.5 节，"
          "按需安装依赖后单独运行。")
    print("  实验报告模板见 docs/实验报告.md。")


if __name__ == "__main__":
    main()
