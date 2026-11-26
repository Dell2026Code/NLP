# -*- coding: utf-8 -*-
"""
BERT 模型在测试集上的评估：生成 outputs/report/bert_sentiment_result.json
测试集划分与 SVM/词典一致（split_train_test, seed=42, 80/20），保证可比。
用法：python scripts/eval_bert.py [--model outputs/models/bert_sentiment]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             f1_score)
from src.sentiment.bert_sentiment import LABELS  # noqa: E402
from src.sentiment.tfidf_svm import split_train_test  # noqa: E402

# 纯离线加载：模型与词表已在本地目录，禁止访问 HF Hub
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="BERT 测试集评估")
    parser.add_argument("--data", default="data/raw/processed/chnsenti_senti.jsonl")
    parser.add_argument("--model", default="outputs/models/bert_sentiment")
    parser.add_argument("--out", default="outputs/report/bert_sentiment_result.json")
    args = parser.parse_args()

    rows = load_jsonl(args.data)
    _, test_rows = split_train_test(rows, 0.8, seed=42)
    print(f"测试集 {len(test_rows)} 条")

    # 直接从本地模型目录加载（离线，不访问 HF Hub）
    from transformers import BertTokenizer, BertForSequenceClassification
    tokenizer = BertTokenizer.from_pretrained(args.model)
    bert = BertForSequenceClassification.from_pretrained(args.model)
    bert.eval()
    enc = tokenizer([r["text"] for r in test_rows],
                    padding=True, truncation=True,
                    max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = bert(**enc).logits
    preds = [LABELS[i] for i in logits.argmax(dim=-1).tolist()]
    y_true = [r["label"] for r in test_rows]

    result = {
        "model": "bert_sentiment",
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro",
                                   zero_division=0)),
        "report": classification_report(y_true, preds, zero_division=0),
        "error_cases": [
            {"text": r["text"], "true": y, "pred": p}
            for r, y, p in zip(test_rows, y_true, preds) if y != p][:20],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("accuracy:", result["accuracy"])
    print("macro_f1:", result["macro_f1"])
    print("已保存:", args.out)


if __name__ == "__main__":
    main()
