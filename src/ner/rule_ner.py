# -*- coding: utf-8 -*-
"""
命名实体识别 Baseline：规则 + jieba 词性标注（本地可跑，无需深度学习依赖）。

识别规则：
  PER 人名    jieba 词性 nr / nrfg
  LOC 地名    jieba 词性 ns
  ORG 机构名  jieba 词性 nt
  TIM 时间    正则匹配（数字+年月日时分、昨天/今天/明天、节假日等）
  PRO 产品名  jieba 词性 nz（其他专名）+ 中英数字混合词（如 Mate 60）

用法：
  python -m src.ner.rule_ner --text "张三在北京的华为公司工作，2023年发布了新产品Mate 60"
  python -m src.ner.rule_ner --data data/sample/ner_sample.jsonl   # 批量 + 评估
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

try:
    import jieba
    import jieba.posseg as pseg
    jieba.setLogLevel(60)
except ImportError:  # pragma: no cover
    raise RuntimeError("未安装 jieba，请先: pip install jieba")

# 时间实体正则
_TIME_PATTERNS = [
    r"\d{4}年\d{1,2}月\d{1,2}日",
    r"\d{4}年\d{1,2}月",
    r"\d{1,2}月\d{1,2}日",
    r"\d{1,2}月\d{1,2}号",
    r"\d{1,2}月",
    r"\d{1,2}日",
    r"\d{1,2}:\d{2}",
    r"\d{1,2}点\d{1,2}分",
    r"\d{1,2}点",
    r"第?[一二三四五六七八九十百千万0-9]+[个]?[季度年代周]",
    r"今年|去年|明年|前年|今年年底|上周|本周|下周|上个月|这个月|下个月|昨天|今天|明天|前天|后天|周末|深夜|清晨|凌晨|上午|中午|下午|傍晚|晚上|夜里",
    r"周[一二三四五六日天]",
    r"星期[一二三四五六日天]",
    r"春节|元旦|中秋节|国庆节|端午节|劳动节|元宵节|圣诞节|双十一|双11|情人节|清明节",
    r"[\u4e00-\u9fff]{2,4}期间",
    r"\d+年",
]
_TIME_RE = re.compile("|".join(f"(?:{p})" for p in _TIME_PATTERNS))

# 产品名增强：品牌词 + 型号规则（nz 之外补充）
_PRO_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*\s?\d+[A-Za-z0-9]*")


class RuleNER:
    """基于 jieba 词性与正则的实体抽取。"""

    def __init__(self):
        self.tags = {"nr": "PER", "nrfg": "PER", "ns": "LOC", "nt": "ORG",
                     "nz": "PRO"}

    # ------------------------------------------------------------------
    def extract(self, text: str) -> dict:
        """抽取实体，返回 {类型: [[实体, 起始, 结束], ...]}（半开区间）。"""
        entities = {"PER": [], "LOC": [], "ORG": [], "PRO": [], "TIM": []}
        if not text:
            return entities

        # 1) jieba 词性（posseg 与分词序列一致，可累加长度得到偏移）
        words = pseg.lcut(text)
        pos = 0
        for word, flag in words:
            t = self.tags.get(flag)
            if t and word.strip() and not self._is_punct(word):
                entities[t].append([word, pos, pos + len(word)])
            pos += len(word)

        # 2) 时间正则
        for m in _TIME_RE.finditer(text):
            name = m.group()
            if name.strip():
                entities["TIM"].append([name, m.start(), m.end()])

        # 3) 产品名：中英数字混合模式（如 Mate 60 / iPhone15）
        for m in _PRO_NAME_RE.finditer(text):
            name = m.group().strip()
            if len(name) >= 2:
                entities["PRO"].append([name, m.start(), m.end()])

        # 合并重叠（保留较长实体），并去重
        for t in entities:
            entities[t] = self._dedup(entities[t])
        return {k: v for k, v in entities.items() if v}

    @staticmethod
    def _is_punct(w: str) -> bool:
        return len(w) == 1 and w in "，。！？；：、“”‘’（）《》【】…—～·,.:;!?()[]{}<>\"'"

    @staticmethod
    def _dedup(items: list) -> list:
        """去掉完全重复项；重叠时保留更长实体。"""
        seen = {}
        for name, s, e in items:
            key = (name, s, e)
            if key in seen:
                continue
            seen[key] = True
            for other in list(seen):
                if other == key:
                    continue
                on, os_, oe = other
                if s <= os_ and oe <= e:      # 新实体包含旧实体
                    seen.pop(other)
                elif os_ <= s and e <= oe:    # 旧实体包含新实体
                    seen[key] = False
                    break
        return [[name, s, e] for (name, s, e), keep in seen.items() if keep]

    # ------------------------------------------------------------------
    def extract_text(self, text: str) -> list:
        """返回扁平实体列表 [(类型, 实体, 起始, 结束)]。"""
        out = []
        for t, items in self.extract(text).items():
            for name, s, e in items:
                out.append((t, name, s, e))
        return out


def _load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ner_metrics(gold_rows: list[dict], ner: RuleNER) -> dict:
    """实体级精确匹配评估：整体与各类型的 P/R/F1。"""
    from collections import defaultdict
    gold_total, pred_total, hit = defaultdict(int), defaultdict(int), defaultdict(int)
    for row in gold_rows:
        text = row["text"]
        gold = row.get("label", {}) or {}
        pred = ner.extract(text)
        # gold 实体集合
        gold_set = {(t, name, s, e)
                    for t, ents in gold.items()
                    for name, s, e in ents}
        pred_set = {(t, name, s, e)
                    for t, ents in pred.items()
                    for name, s, e in ents}
        types = set([t for t, _, _, _ in gold_set]) | set([t for t, _, _, _ in pred_set])
        for t in types:
            gt = {(n, s, e) for (tt, n, s, e) in gold_set if tt == t}
            pt = {(n, s, e) for (tt, n, s, e) in pred_set if tt == t}
            gold_total[t] += len(gt)
            pred_total[t] += len(pt)
            hit[t] += len(gt & pt)

    def prf(g, p, h):
        prec = h / p if p else 0.0
        rec = h / g if g else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return prec, rec, f1

    result = {"model": "rule_ner"}
    for t in sorted(set(gold_total) | set(pred_total)):
        p_, r_, f_ = prf(gold_total[t], pred_total[t], hit[t])
        result[t] = {"precision": round(p_, 4), "recall": round(r_, 4),
                     "f1": round(f_, 4),
                     "gold": gold_total[t], "pred": pred_total[t], "hit": hit[t]}
    g_all = sum(gold_total.values())
    p_all = sum(pred_total.values())
    h_all = sum(hit.values())
    p_, r_, f_ = prf(g_all, p_all, h_all)
    result["overall"] = {"precision": round(p_, 4), "recall": round(r_, 4),
                         "f1": round(f_, 4),
                         "gold": g_all, "pred": p_all, "hit": h_all}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="规则 + jieba 词性 NER")
    parser.add_argument("--text", default=None, help="对单条文本抽取实体")
    parser.add_argument("--data", default=os.path.join("data", "sample",
                                                       "ner_sample.jsonl"),
                        help="NER 标注数据（用于批量评估）")
    args = parser.parse_args()

    ner = RuleNER()
    if args.text:
        print(f"文本: {args.text}")
        for t, name, s, e in ner.extract_text(args.text):
            print(f"  {t:4s} {name!r}  [{s},{e})")
        return

    rows = _load_jsonl(args.data)
    result = ner_metrics(rows, ner)
    print(f"样本数: {len(rows)}")
    print(f"{'类型':6s} {'精确率':>8s} {'召回率':>8s} {'F1':>8s} {'gold':>6s} {'pred':>6s} {'hit':>6s}")
    for t in sorted(set(result) - {"model"}):
        r = result[t]
        print(f"{t:6s} {r['precision']:8.4f} {r['recall']:8.4f} {r['f1']:8.4f} "
              f"{r['gold']:6d} {r['pred']:6d} {r['hit']:6d}")

    os.makedirs(os.path.join("outputs", "report"), exist_ok=True)
    with open(os.path.join("outputs", "report", "rule_ner_result.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("\n评估结果已保存: outputs/report/rule_ner_result.json")


if __name__ == "__main__":
    main()
