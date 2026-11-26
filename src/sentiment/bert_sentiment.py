# -*- coding: utf-8 -*-
"""
情感分析进阶方案：BERT / RoBERTa 微调（预训练模型）。

说明：
  - 依赖：torch、transformers（按需安装，见 README）
  - 模型：bert-base-chinese（首次运行下载约 400MB；
    国内加速: 设置环境变量 HF_ENDPOINT=https://hf-mirror.com）
  - 标签：positive / negative / neutral

用法：
  训练：
    python -m src.sentiment.bert_sentiment --train data/processed/chnsenti_senti.jsonl \
        --dev data/processed/chnsenti_senti.jsonl --epochs 3

  推理：
    python -m src.sentiment.bert_sentiment --text "这家餐厅味道不错" \
        --model outputs/models/bert_sentiment
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

try:
    import torch
    from torch.utils.data import Dataset
    from transformers import (BertTokenizer, BertForSequenceClassification,
                              Trainer, TrainingArguments)
except ImportError:
    raise RuntimeError(
        "缺少深度学习依赖，请先安装:\n"
        "  pip install torch transformers\n"
        "（此模块为可选进阶方案，不影响词典/SVM 情感分析运行）")

LABELS = ["negative", "neutral", "positive"]   # 固定顺序，保证 id 稳定
LABEL2ID = {l: i for i, l in enumerate(LABELS)}


class SentimentDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer: BertTokenizer,
                 max_len: int = 128):
        enc = tokenizer([r["text"] for r in rows], padding="max_length",
                        truncation=True, max_length=max_len,
                        return_tensors="pt")
        self.input_ids = enc["input_ids"]
        self.attention = enc["attention_mask"]
        self.labels = torch.tensor([LABEL2ID[r["label"]] for r in rows],
                                   dtype=torch.long)
        self.n = len(rows)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {"input_ids": self.input_ids[i],
                "attention_mask": self.attention[i],
                "labels": self.labels[i]}


class BertSentiment:
    def __init__(self, model_name: str = "bert-base-chinese"):
        # 注意：构造时不要调用 from_pretrained(model_name)，否则会尝试访问
        # HuggingFace Hub 下载 bert-base-chinese 的词表（内网/代理环境会 502）。
        # 词表延迟到 train()/predict() 时加载，load() 则直接从本地模型目录读取。
        self.model_name = model_name
        self.model = None
        self.tokenizer = None

    def _ensure_tokenizer(self):
        if self.tokenizer is None:
            self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        return self.tokenizer

    def train(self, train_rows: list[dict], dev_rows: list[dict] | None = None,
              epochs: int = 3, batch_size: int = 16, lr: float = 2e-5,
              max_len: int = 128, output_dir: str = "outputs/models/bert_sentiment"):
        tokenizer = self._ensure_tokenizer()
        self.model = BertForSequenceClassification.from_pretrained(
            self.model_name, num_labels=len(LABELS))
        train_ds = SentimentDataset(train_rows, tokenizer, max_len)
        dev_ds = SentimentDataset(dev_rows, tokenizer, max_len) if dev_rows else None
        # transformers 新旧版本参数兼容：新版使用 eval_strategy
        _ev = "epoch" if dev_ds else "no"
        try:
            from transformers import __version__ as _tv
            _major = int(_tv.split(".")[0])
        except Exception:  # noqa: BLE001
            _major = 4
        _kws = dict(output_dir=output_dir, num_train_epochs=epochs,
                    per_device_train_batch_size=batch_size,
                    per_device_eval_batch_size=batch_size,
                    learning_rate=lr, logging_steps=50,
                    save_strategy="epoch", fp16=False, report_to=[])
        if _major >= 5:
            _kws["eval_strategy"] = _ev
        else:
            _kws["evaluation_strategy"] = _ev
        args = TrainingArguments(**_kws)
        trainer = Trainer(model=self.model, args=args,
                          train_dataset=train_ds, eval_dataset=dev_ds)
        trainer.train()
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        return trainer

    def predict(self, text: str) -> str:
        if self.model is None:
            raise RuntimeError("模型未加载，请先训练或 load()")
        self.model.eval()
        enc = self._ensure_tokenizer()(text, return_tensors="pt", truncation=True,
                                       max_length=128)
        with torch.no_grad():
            logits = self.model(**enc).logits
        idx = int(logits.argmax(dim=-1)[0])
        return LABELS[idx]

    def predict_batch(self, texts: list[str]) -> list[str]:
        return [self.predict(t) for t in texts]

    def evaluate(self, test_rows: list[dict]) -> dict:
        from sklearn.metrics import accuracy_score, f1_score, classification_report
        y_true = [r["label"] for r in test_rows]
        y_pred = self.predict_batch([r["text"] for r in test_rows])
        return {
            "model": "bert_sentiment",
            "n": len(y_true),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro",
                                       zero_division=0)),
            "report": classification_report(y_true, y_pred, zero_division=0),
            "error_cases": [
                {"text": r["text"], "true": y, "pred": p}
                for r, y, p in zip(test_rows, y_true, y_pred) if y != p][:20],
        }

    def save(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def load(self, path: str) -> "BertSentiment":
        self.model = BertForSequenceClassification.from_pretrained(path)
        self.tokenizer = BertTokenizer.from_pretrained(path)
        self.model_name = path
        return self


def _load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="BERT 情感分类微调与推理")
    parser.add_argument("--train", default=None, help="训练数据 JSONL")
    parser.add_argument("--dev", default=None, help="验证数据 JSONL")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--model", default="outputs/models/bert_sentiment",
                        help="模型输出/加载目录")
    parser.add_argument("--text", default=None, help="推理：单条文本")
    args = parser.parse_args()

    model = BertSentiment()
    if args.train:
        train_rows = _load_jsonl(args.train)
        dev_rows = _load_jsonl(args.dev) if args.dev else None
        print(f"训练集 {len(train_rows)} 条"
              + (f", 验证集 {len(dev_rows)} 条" if dev_rows else ""))
        model.train(train_rows, dev_rows, args.epochs, args.batch_size,
                    output_dir=args.model)
        print(f"模型已保存: {args.model}")
    elif args.text:
        model.load(args.model)
        print(f"文本: {args.text}")
        print(f"预测: {model.predict(args.text)}")
    else:
        print("请指定 --train 训练，或 --text + --model 推理。")


if __name__ == "__main__":
    main()
