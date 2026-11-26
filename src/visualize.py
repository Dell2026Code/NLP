# -*- coding: utf-8 -*-
"""
结果可视化模块：词云、情感分布、实体类型统计、混淆矩阵。

说明：
  - 依赖：matplotlib、wordcloud
  - 自动探测中文字体（Windows: SimHei / Microsoft YaHei 等），
    也可用 --font 手动指定字体路径
  - 所有图片输出到 outputs/figures/

用法：
  python -m src.visualize --data data/sample/sentiment_sample.jsonl \
      --ner-data data/sample/ner_sample.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib
matplotlib.use("Agg")  # 无界面环境
import matplotlib.pyplot as plt

OUT_DIR = os.path.join("outputs", "figures")

# 候选中文字体（Windows）
_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",      # 微软雅黑
    "C:/Windows/Fonts/msyh.ttf",
    "C:/Windows/Fonts/simhei.ttf",    # 黑体
    "C:/Windows/Fonts/simsun.ttc",    # 宋体
    "C:/Windows/Fonts/Deng.ttf",      # 等线
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",  # Linux 文泉驿
    "/System/Library/Fonts/PingFang.ttc",            # macOS 苹方
]


def find_chinese_font() -> str:
    """返回可用的中文字体路径；找不到则返回 None。"""
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def _setup_matplotlib(font_path: str | None) -> None:
    if font_path:
        from matplotlib import font_manager
        font_manager.fontManager.addfont(font_path)
        name = font_manager.FontProperties(fname=font_path).get_name()
        plt.rcParams["font.sans-serif"] = [name, "sans-serif"]
    else:
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei",
                                           "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False


def _save(fig, name: str) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存: {path}")
    return path


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
def plot_wordcloud(texts: list[str], font_path: str | None) -> str:
    """词云：汇总所有文本的高频词。"""
    from wordcloud import WordCloud
    from src.preprocess import TextPreprocessor

    tp = TextPreprocessor(keep_stopwords=False, keep_punct=False)
    corpus = " ".join(" ".join(tp.process(t)) for t in texts)
    wc = WordCloud(font_path=font_path or find_chinese_font(),
                   width=1200, height=800, background_color="white",
                   max_words=200, collocations=False)
    wc.generate(corpus)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("评论高频词词云")
    return _save(fig, "wordcloud.png")


def plot_sentiment_distribution(rows: list[dict]) -> str:
    """情感分布：柱状图 + 饼图。"""
    from collections import Counter
    counts = Counter(r["label"] for r in rows)
    labels = ["positive", "negative", "neutral"]
    values = [counts.get(l, 0) for l in labels]
    cn = {"positive": "正面", "negative": "负面", "neutral": "中性"}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # 柱状图
    bars = axes[0].bar(labels, values, color=["#4CAF50", "#F44336", "#9E9E9E"])
    for b, v in zip(bars, values):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.5, str(v),
                     ha="center")
    axes[0].set_title("情感分布（柱状图）")
    axes[0].set_ylabel("样本数")
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels([cn[l] for l in labels])
    # 饼图
    axes[1].pie(values, labels=[cn[l] for l in labels], autopct="%1.1f%%",
                colors=["#4CAF50", "#F44336", "#9E9E9E"],
                startangle=90, counterclock=False)
    axes[1].set_title("情感分布（饼图）")
    fig.tight_layout()
    return _save(fig, "sentiment_distribution.png")


def plot_entity_statistics(ner_rows: list[dict]) -> str:
    """实体类型统计：各类型实体数量柱状图。"""
    from collections import Counter
    counter = Counter()
    for r in ner_rows:
        for t, ents in (r.get("label") or {}).items():
            counter[t] += len(ents)
    types = sorted(counter)
    values = [counter[t] for t in types]
    cn = {"PER": "人名", "LOC": "地名", "ORG": "机构名",
          "PRO": "产品名", "TIM": "时间"}
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(types, values, color="#2196F3")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.2, str(v), ha="center")
    ax.set_title("实体类型统计")
    ax.set_ylabel("实体数量")
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels([cn.get(t, t) for t in types])
    fig.tight_layout()
    return _save(fig, "entity_statistics.png")


def plot_confusion_matrix(matrix: list[list], labels: list[str],
                          title: str = "混淆矩阵") -> str:
    """混淆矩阵热力图。matrix: 二维列表。"""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return _save(fig, "confusion_matrix.png")


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="结果可视化")
    parser.add_argument("--data", default=os.path.join("data", "sample",
                                                       "sentiment_sample.jsonl"),
                        help="情感数据 JSONL")
    parser.add_argument("--ner-data", default=os.path.join("data", "sample",
                                                           "ner_sample.jsonl"),
                        help="NER 数据 JSONL")
    parser.add_argument("--font", default=None, help="中文字体路径")
    parser.add_argument("--confusion", default=None, nargs="+",
                        help="混淆矩阵 JSON 文件路径（含 matrix 与 labels）")
    args = parser.parse_args()

    font = args.font or find_chinese_font()
    if font:
        print(f"使用中文字体: {font}")
    else:
        print("警告: 未找到中文字体，图表中文可能显示为方块。")
    _setup_matplotlib(font)

    if args.data and os.path.exists(args.data):
        rows = load_jsonl(args.data)
        print(f"[情感数据] {len(rows)} 条")
        print(plot_wordcloud([r["text"] for r in rows], font))
        print(plot_sentiment_distribution(rows))

    if args.ner_data and os.path.exists(args.ner_data):
        ner_rows = load_jsonl(args.ner_data)
        print(f"[NER数据] {len(ner_rows)} 条")
        print(plot_entity_statistics(ner_rows))

    if args.confusion:
        import json as _json
        for p in args.confusion:
            obj = _json.load(open(p, encoding="utf-8"))
            labels = obj.get("labels") or list(obj.get("matrix"))
            plot_confusion_matrix(obj["matrix"], labels)


if __name__ == "__main__":
    main()
