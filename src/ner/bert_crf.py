# -*- coding: utf-8 -*-
"""
命名实体识别进阶方案二：BERT + CRF（序列标注，预训练模型）。

说明：
  - 依赖：torch、transformers、pytorch-crf（体积较大，按需安装）
      pip install torch transformers pytorch-crf
      无 GPU 时建议 CPU 版 torch: pip install torch --index-url https://download.pytorch.org/whl/cpu
  - 模型：bert-base-chinese（首次运行自动下载约 400MB 预训练权重，
    国内可设置环境变量 HF_ENDPOINT=https://hf-mirror.com 加速）
  - 数据：统一 {"text","label"} 格式（label 为 {类型: [[实体, s, e]]}），
    训练时自动转换为 BIO 序列。

用法：
  训练（用 data/processed 下 CLUENER 数据效果更好）：
    python -m src.ner.bert_crf --train data/processed/ner_cluener_train.jsonl \
        --dev data/processed/ner_cluener_dev.jsonl --epochs 3

  推理：
    python -m src.ner.bert_crf --text "张三在北京的华为公司工作" --model outputs/models/bert_crf
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (BertTokenizer, BertModel, BertPreTrainedModel,
                              BertConfig, Trainer, TrainingArguments)
    from torchcrf import CRF
except ImportError:
    raise RuntimeError(
        "缺少深度学习依赖，请先安装:\n"
        "  pip install torch transformers pytorch-crf\n"
        "（此模块为可选进阶方案，不影响规则版 NER 运行）")

ENTITY_TYPES = ["PER", "LOC", "ORG", "PRO", "TIM"]
TAG2ID = {"O": 0}
for t in ENTITY_TYPES:
    TAG2ID[f"B-{t}"] = len(TAG2ID)
    TAG2ID[f"I-{t}"] = len(TAG2ID)
ID2TAG = {v: k for k, v in TAG2ID.items()}


# ---------------------------------------------------------------------------
# 数据工具：统一标注格式 -> BIO 序列
# ---------------------------------------------------------------------------
def text_to_bio(text: str, label: dict) -> list[str]:
    """将 {类型: [[实体, s, e]]} 转换为字符级 BIO 标签。"""
    bio = ["O"] * len(text)
    for t, ents in (label or {}).items():
        if t not in ENTITY_TYPES:
            continue
        for name, s, e in ents:
            if not (0 <= s < e <= len(text)):
                continue
            bio[s] = f"B-{t}"
            for i in range(s + 1, e):
                bio[i] = f"I-{t}"
    return bio


class NerDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer: BertTokenizer, max_len: int = 128):
        self.texts, self.bio, self.labels = [], [], []
        for r in rows:
            bio = text_to_bio(r["text"], r.get("label") or {})
            # 字符级 tokenize + BIO 对齐
            tokens, labels = [], []
            for ch, tag in zip(r["text"], bio):
                ts = tokenizer.tokenize(ch)
                if not ts:  # 特殊字符可能 tokenize 为空
                    ts = [ch]
                tokens.extend(ts)
                labels.extend([tag] + ["O"] * (len(ts) - 1))
            enc = tokenizer(tokens, is_split_into_words=True,
                            max_length=max_len, truncation=True,
                            padding="max_length", return_tensors="pt")
            tag_ids = [TAG2ID.get(t, 0) for t in labels][:max_len]
            tag_ids = tag_ids + [0] * (max_len - len(tag_ids))
            self.texts.append(enc["input_ids"][0])
            self.attention = enc["attention_mask"][0]
            self.labels.append(torch.tensor(tag_ids, dtype=torch.long))
        self.n = len(rows)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {"input_ids": self.texts[i],
                "attention_mask": self.attention[i],
                "labels": self.labels[i]}


# ---------------------------------------------------------------------------
# 模型：BERT + 线性层 + CRF
# ---------------------------------------------------------------------------
class BertCrfForNer(BertPreTrainedModel):
    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert = BertModel(config)
        self.dropout = torch.nn.Dropout(config.hidden_dropout_prob)
        self.classifier = torch.nn.Linear(config.hidden_size, len(TAG2ID))
        self.crf = CRF(len(TAG2ID), batch_first=True)
        self.init_weights()

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        logits = self.classifier(self.dropout(outputs[0]))
        mask = attention_mask.bool()
        if labels is not None:
            return -self.crf(logits, labels, mask=mask)
        preds = self.crf.decode(logits, mask=mask)
        return preds


def bio_to_entities(text: str, pred_tags: list[str]) -> dict:
    """BIO 序列 -> {类型: [[实体, s, e]]}（字符级对齐）。"""
    result = {}
    i = 0
    while i < len(pred_tags):
        tag = pred_tags[i]
        if tag.startswith("B-"):
            t = tag[2:]
            j = i + 1
            while j < len(pred_tags) and pred_tags[j] == f"I-{t}":
                j += 1
            name = text[i:j]
            if name.strip():
                result.setdefault(t, []).append([name, i, j])
            i = j
        else:
            i += 1
    return result


# ---------------------------------------------------------------------------
# 训练与推理
# ---------------------------------------------------------------------------
class BertCrfNer:
    def __init__(self, model_name: str = "bert-base-chinese"):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model_name = model_name
        self.model = None

    def train(self, train_rows: list[dict], dev_rows: list[dict] | None = None,
              epochs: int = 3, batch_size: int = 16, lr: float = 2e-5,
              max_len: int = 128, output_dir: str = "outputs/models/bert_crf"):
        config = BertConfig.from_pretrained(self.model_name)
        self.model = BertCrfForNer(config)
        train_ds = NerDataset(train_rows, self.tokenizer, max_len)
        dev_ds = NerDataset(dev_rows, self.tokenizer, max_len) if dev_rows else None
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
        self.tokenizer.save_pretrained(output_dir)
        return trainer

    def predict(self, text: str) -> dict:
        if self.model is None:
            raise RuntimeError("模型未加载，请先训练或 load()")
        self.model.eval()
        tokens = self.tokenizer.tokenize(text)
        enc = self.tokenizer(tokens, is_split_into_words=True,
                             return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            preds = self.model(**enc)[0][0]  # CRF 解码结果
        # 与文本字符对齐：仅取 text 长度内的标签
        tags = [ID2TAG.get(i, "O") for i in preds][:len(text)]
        return bio_to_entities(text, tags)

    def save(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def load(self, path: str) -> "BertCrfNer":
        config = BertConfig.from_pretrained(path)
        self.model = BertCrfForNer.from_pretrained(path, config=config)
        self.tokenizer = BertTokenizer.from_pretrained(path)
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
    parser = argparse.ArgumentParser(description="BERT + CRF 命名实体识别")
    parser.add_argument("--train", default=None, help="训练数据 JSONL")
    parser.add_argument("--dev", default=None, help="验证数据 JSONL")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--model", default="outputs/models/bert_crf",
                        help="模型输出/加载目录")
    parser.add_argument("--text", default=None, help="推理：单条文本")
    args = parser.parse_args()

    ner = BertCrfNer()
    if args.train:
        train_rows = _load_jsonl(args.train)
        dev_rows = _load_jsonl(args.dev) if args.dev else None
        print(f"训练集 {len(train_rows)} 条"
              + (f", 验证集 {len(dev_rows)} 条" if dev_rows else ""))
        ner.train(train_rows, dev_rows, args.epochs, args.batch_size,
                  output_dir=args.model)
        print(f"模型已保存: {args.model}")
    elif args.text:
        ner.load(args.model)
        result = ner.predict(args.text)
        print(f"文本: {args.text}")
        for t, items in result.items():
            for name, s, e in items:
                print(f"  {t:4s} {name!r}  [{s},{e})")
    else:
        print("请指定 --train 训练，或 --text + --model 推理。")


if __name__ == "__main__":
    main()
