# -*- coding: utf-8 -*-
"""
情感分析 Baseline：TF-IDF 特征 + 线性 SVM 分类器（监督学习，传统方法）。

流程：
  1. 读取统一格式数据（{"text","label"} JSONL）
  2. jieba 分词 + 去停用词 + 标准化（复用 src.preprocess）
  3. TF-IDF 向量化（支持 1-2 gram）
  4. LinearSVC 训练
  5. 评估：准确率 / 宏平均 F1 / 分类报告；保存模型

用法：
  python -m src.sentiment.tfidf_svm --train data/sample/sentiment_sample.jsonl \
      --test data/sample/sentiment_sample.jsonl --split 0.8
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

try:
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    from sklearn.metrics import (accuracy_score, f1_score,
                                 classification_report, confusion_matrix)
except ImportError:  # pragma: no cover
    raise RuntimeError("缺少 sklearn，请先: pip install scikit-learn")

from src.preprocess import TextPreprocessor  # noqa: E402


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def split_train_test(rows: list[dict], ratio: float = 0.8, seed: int = 42):
    """按 ratio 分层划分训练/测试集。"""
    import random
    rng = random.Random(seed)
    by_label = {}
    for i, r in enumerate(rows):
        by_label.setdefault(r["label"], []).append(i)
    train_idx, test_idx = [], []
    for idxs in by_label.values():
        rng.shuffle(idxs)
        cut = max(1, int(len(idxs) * ratio))
        train_idx += idxs[:cut]
        test_idx += idxs[cut:]
    return ([rows[i] for i in train_idx], [rows[i] for i in test_idx])


class TfidfSVM:
    """TF-IDF + 线性 SVM 情感分类器。"""

    def __init__(self, C: float = 1.0, ngram_range=(1, 2),
                 use_stopwords: bool = False):
        self.tp = TextPreprocessor(keep_stopwords=use_stopwords)
        self.vectorizer = TfidfVectorizer(
            tokenizer=self._tokenize,
            token_pattern=None,   # 使用自定义 tokenizer 时禁用默认正则分词，避免警告
            ngram_range=ngram_range,
            max_features=50000,
        )
        self.clf = LinearSVC(C=C, random_state=42, max_iter=5000)
        self.classes_ = None

    def _tokenize(self, text: str) -> list[str]:
        return self.tp.process(text)

    # ------------------------------------------------------------------
    def fit(self, rows: list[dict]) -> "TfidfSVM":
        X = self.vectorizer.fit_transform([r["text"] for r in rows])
        y = [r["label"] for r in rows]
        self.clf.fit(X, y)
        self.classes_ = sorted(set(y))
        return self

    def predict(self, text: str) -> str:
        X = self.vectorizer.transform([text])
        return self.clf.predict(X)[0]

    def predict_batch(self, texts: list[str]) -> list[str]:
        X = self.vectorizer.transform(texts)
        return list(self.clf.predict(X))

    # ------------------------------------------------------------------
    def evaluate(self, test_rows: list[dict], model_name: str = "tfidf_svm") -> dict:
        y_true = [r["label"] for r in test_rows]
        y_pred = self.predict_batch([r["text"] for r in test_rows])
        result = {
            "model": model_name,
            "n": len(y_true),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro",
                                       zero_division=0)),
            "report": classification_report(y_true, y_pred, zero_division=0),
            "confusion_matrix": confusion_matrix(
                y_true, y_pred,
                labels=sorted(set(y_true) | set(y_pred))).tolist(),
            "error_cases": [
                {"text": r["text"], "true": y, "pred": p}
                for r, y, p in zip(test_rows, y_true, y_pred) if y != p
            ][:20],
        }
        return result

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "clf": self.clf,
                     "classes": self.classes_}, path)

    @classmethod
    def load(cls, path: str) -> "TfidfSVM":
        obj = cls()
        data = joblib.load(path)
        obj.vectorizer, obj.clf, obj.classes_ = (
            data["vectorizer"], data["clf"], data["classes"])
        return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="TF-IDF + SVM 情感分类")
    parser.add_argument("--train", default=os.path.join("data", "sample",
                                                        "sentiment_sample.jsonl"),
                        help="训练数据 JSONL")
    parser.add_argument("--test", default=None, help="测试数据 JSONL（默认同训练并划分）")
    parser.add_argument("--split", type=float, default=0.8,
                        help="无独立测试集时训练/测试划分比例")
    parser.add_argument("--text", default=None, help="对单条文本预测（调试）")
    args = parser.parse_args()

    train_rows = load_jsonl(args.train)
    if args.test:
        test_rows = load_jsonl(args.test)
    else:
        train_rows, test_rows = split_train_test(train_rows, args.split)

    print(f"训练集 {len(train_rows)} 条, 测试集 {len(test_rows)} 条")
    model = TfidfSVM()
    model.fit(train_rows)

    if args.text:
        print(f"文本: {args.text}")
        print(f"预测: {model.predict(args.text)}")
        return

    result = model.evaluate(test_rows)
    print(f"准确率 Accuracy : {result['accuracy']:.4f}")
    print(f"宏平均 F1       : {result['macro_f1']:.4f}")
    print("\n分类报告:")
    print(result["report"])
    print("\n错误案例（前 20 个）:")
    for e in result["error_cases"]:
        print(f"  text={e['text']!r}  true={e['true']}  pred={e['pred']}")

    out_dir = os.path.join("outputs", "models")
    model_path = os.path.join(out_dir, "tfidf_svm.joblib")
    model.save(model_path)
    print(f"\n模型已保存: {model_path}")

    report_dir = os.path.join("outputs", "report")
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, "tfidf_svm_result.json"), "w",
              encoding="utf-8") as f:
        json.dump({k: v for k, v in result.items() if k != "report"},
                  f, ensure_ascii=False, indent=2)
    print(f"评估结果已保存: {os.path.join(report_dir, 'tfidf_svm_result.json')}")


if __name__ == "__main__":
    main()
