# -*- coding: utf-8 -*-
"""
命名实体识别进阶方案一：HanLP（基于预训练模型的流水线）。

说明：
  - 需要安装 hanlp：pip install hanlp
  - 首次运行会自动下载预训练模型（数百 MB），耗时较长；
    建议在国内网络使用 hf-mirror 镜像或设置 HANLP_MODEL_ROOT 缓存目录。
  - 模型选用 CLUENER 训练的 ALBERT 模型（覆盖人名/地名/机构名等细粒度实体），
    若下载失败则回退到 MSRA 模型（覆盖 PER/LOC/ORG）。

用法：
  python -m src.ner.hanlp_ner --text "张三在北京的华为公司工作"
  python -m src.ner.hanlp_ner --data data/sample/ner_sample.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# 类型映射：HanLP 输出类型 -> 本项目五类
TYPE_MAP = {
    "PER": "PER", "person": "PER", "name": "PER", "人名": "PER",
    "LOC": "LOC", "location": "LOC", "address": "LOC", "scene": "LOC", "地名": "LOC",
    "ORG": "ORG", "organization": "ORG", "company": "ORG", "government": "ORG",
    "机构名": "ORG",
    "PRO": "PRO", "product": "PRO", "movie": "PRO", "game": "PRO", "book": "PRO",
    "position": "PRO", "职位": "PRO",
    "TIM": "TIM", "time": "TIM", "date": "TIM", "时间": "TIM",
}


def _load_model():
    try:
        import hanlp
    except ImportError:
        raise RuntimeError(
            "未安装 hanlp，请先: pip install hanlp\n"
            "HanLP 为可选进阶依赖，不安装不影响规则版 NER 运行。")
    # 优先使用 CLUENER 模型（实体类别更贴合本项目）
    for attr in ("CLUENER2020_ALBERT_BASE_ZH", "MSRA_NER_ALBERT_BASE_ZH"):
        try:
            model_path = getattr(hanlp.pretrained.ner, attr)
            return hanlp.load(model_path)
        except Exception as e:  # noqa: BLE001
            print(f"[hanlp] 加载 {attr} 失败: {e}")
    raise RuntimeError("HanLP 模型加载失败，请检查网络与模型缓存。")


class HanlpNER:
    """HanLP 实体识别封装，输出统一为 {类型: [[实体, 起始, 结束]]}。"""

    def __init__(self):
        self.model = _load_model()

    def extract(self, text: str) -> dict:
        # HanLP 返回 [(实体, 类型, 起始, 结束), ...]
        out = self.model(text)
        result = {}
        for name, etype, start, end in out:
            t = TYPE_MAP.get(etype)
            if t is None:
                continue
            result.setdefault(t, []).append([name, start, end])
        return {k: v for k, v in result.items() if v}

    def extract_text(self, text: str) -> list:
        out = []
        for t, items in self.extract(text).items():
            for name, s, e in items:
                out.append((t, name, s, e))
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="HanLP 命名实体识别")
    parser.add_argument("--text", default=None, help="对单条文本抽取实体")
    parser.add_argument("--data", default=None, help="NER 标注数据（批量评估）")
    args = parser.parse_args()

    ner = HanlpNER()
    if args.text:
        print(f"文本: {args.text}")
        for t, name, s, e in ner.extract_text(args.text):
            print(f"  {t:4s} {name!r}  [{s},{e})")
        return

    if args.data:
        from src.ner.rule_ner import _load_jsonl, ner_metrics
        rows = _load_jsonl(args.data)
        result = ner_metrics(rows, ner)
        print(f"样本数: {len(rows)}")
        for t in sorted(set(result) - {"model"}):
            r = result[t]
            print(f"{t:6s} P={r['precision']:.4f} R={r['recall']:.4f} "
                  f"F1={r['f1']:.4f} (gold={r['gold']}, pred={r['pred']}, hit={r['hit']})")
        return

    print("请使用 --text 指定文本，或 --data 指定标注数据文件。")


if __name__ == "__main__":
    main()
