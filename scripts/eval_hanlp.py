# -*- coding: utf-8 -*-
"""
HanLP NER 评估（在安装了 hanlp 的环境中运行，建议独立 venv）：
  分词 -> NER(token 级偏移) -> 换算为字符偏移 -> 实体级 P/R/F1 -> 写 JSON

用法（项目根目录）：
  python scripts/eval_hanlp.py --text "张三在北京的华为公司工作"
  python scripts/eval_hanlp.py --data data/raw/processed/ner_cluener_dev.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)          # 统一以项目根为工作目录，保证 data/、outputs/ 相对路径可用

# HanLP 类型 -> 本项目五类（与 src/ner/hanlp_ner.py 保持一致，补 title）
TYPE_MAP = {
    "PER": "PER", "person": "PER", "name": "PER", "人名": "PER",
    "LOC": "LOC", "location": "LOC", "address": "LOC", "scene": "LOC", "地名": "LOC",
    "ORG": "ORG", "organization": "ORG", "company": "ORG", "government": "ORG",
    "机构名": "ORG",
    "PRO": "PRO", "product": "PRO", "movie": "PRO", "game": "PRO", "book": "PRO",
    "position": "PRO", "title": "PRO", "职位": "PRO",
    "TIM": "TIM", "time": "TIM", "date": "TIM", "时间": "TIM",
}


def token_offsets(tokens: list[str], text: str) -> list[tuple[int, int]]:
    """把分词结果映射回原文的字符区间（顺序扫描，鲁棒处理重复词）。"""
    offs, cur = [], 0
    for t in tokens:
        if not t:
            offs.append((cur, cur))
            continue
        pos = text.find(t, cur)
        if pos < 0:                      # 兜底：分词与原文有空白/标点差异时从头找
            pos = text.find(t)
        if pos < 0:                      # 仍找不到就按当前位置顺序排列
            pos = cur
        offs.append((pos, pos + len(t)))
        cur = pos + len(t)
    return offs


class HanLPAdapter:
    """对外提供 extract(text) -> {类型: [[实体, s, e]]}，供 ner_metrics 调用。"""

    def __init__(self):
        import hanlp
        self.tok = hanlp.load(hanlp.pretrained.tok.FINE_ELECTRA_SMALL_ZH)
        self.ner = hanlp.load(hanlp.pretrained.ner.CLUENER2020_ALBERT_BASE_ZH)

    def _spans(self, tokens: list[str]) -> list:
        out = self.ner(tokens)
        if out and isinstance(out[0], list):   # 兼容 [[(name,type,s,e), ...]] 的外层列表
            out = out[0]
        return out

    def extract(self, text: str) -> dict:
        tokens = list(self.tok(text))
        spans = self._spans(tokens)
        offs = token_offsets(tokens, text)
        result: dict = {}
        for item in spans:
            name, etype, ts, te = item[0], item[1], int(item[2]), int(item[3])
            t = TYPE_MAP.get(etype) or TYPE_MAP.get(str(etype).lower())
            if t is None:
                continue
            if not (0 <= ts < te <= len(offs)):
                continue
            s, e = offs[ts][0], offs[te - 1][1]
            if e > s:
                result.setdefault(t, []).append([name, s, e])
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="HanLP NER 评估")
    parser.add_argument("--text", default=None, help="单句演示")
    parser.add_argument("--data",
                        default="data/raw/processed/ner_cluener_dev.jsonl",
                        help="标注数据 JSONL")
    parser.add_argument("--result",
                        default="outputs/report/hanlp_ner_result.json",
                        help="评估结果输出路径")
    args = parser.parse_args()

    ner = HanLPAdapter()

    if args.text:
        print(f"文本: {args.text}")
        for t, ents in ner.extract(args.text).items():
            for name, s, e in ents:
                print(f"  {t:4s} {name!r}  [{s},{e})  原文切片={args.text[s:e]!r}")
        return

    from src.ner.rule_ner import _load_jsonl, ner_metrics
    rows = _load_jsonl(args.data)
    result = ner_metrics(rows, ner)
    result["model"] = "hanlp"

    print(f"样本数: {len(rows)}")
    for t in sorted(set(result) - {"model"}):
        r = result[t]
        print(f"  {t:6s} P={r['precision']:.4f} R={r['recall']:.4f} "
              f"F1={r['f1']:.4f} (gold={r['gold']}, pred={r['pred']}, hit={r['hit']})")

    os.makedirs(os.path.dirname(args.result), exist_ok=True)
    with open(args.result, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"评估结果已保存: {args.result}")


if __name__ == "__main__":
    main()