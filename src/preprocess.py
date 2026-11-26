# -*- coding: utf-8 -*-
"""
文本预处理模块：分词、去噪、标准化。

功能：
  - clean_text : 去 HTML 标签、URL、多余空白、特殊符号、表情等噪声
  - normalize  : 全角转半角、英文小写化、统一标点
  - segment    : jieba 分词（可去停用词、可保留标点）
  - preprocess : 一键流水线（clean -> normalize -> segment）

用法：
  from src.preprocess import TextPreprocessor
  tp = TextPreprocessor(keep_stopwords=False)
  words = tp.process("这家餐厅味道不错，但上菜太慢！")
  # -> ['餐厅', '味道', '不错', '上菜', '太慢']

说明：本模块不改变字符长度语义（清洗针对整段文本）；
      NER 使用原始文本与字符级偏移，不受分词影响（见 src/ner/rule_ner.py）。
"""
from __future__ import annotations

import re

# jieba 为可选导入失败时给出提示，保证模块可 import
try:
    import jieba
    jieba.setLogLevel(60)  # 关闭 jieba 初始化日志
except ImportError:  # pragma: no cover
    jieba = None

# ---------------------------------------------------------------------------
# 内置常用中文停用词表（轻量版）
# ---------------------------------------------------------------------------
STOPWORDS = set("""的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 它们 这个 那个 这些 那些 在 有 我 你 他 她 它 不 也 很 还 又 更 但 但是 因为 所以 如果 然后 而且 虽然 只是 可是 不过 还是 已经 可以 应该 可能 一定 这样 那样 怎么 什么 为什么 如何 哪里 谁 哪 得 地 之 其 于 以 为 对 从 到 被 把 让 向 跟 给 比 按 据 通过 关于 对于 随着 作为 由于 除了 包括 其中 以及 等 等等 之 与 并 或 若 因 故 即 则 乃 且 亦 尚 未 曾 岂 惟 只 仅 但 却 仍 皆 均 尽 数 每 各 某 该 本 此 彼 上述 如下 如下 例如 比如 譬如 所谓 至于 甚至 尤其 特别 非常 十分 相当 比较 相对 稍微 有点儿 几乎 大约 大概 左右 上下 前后 内外 中间 之间 之中 之内 之外 以前 以后 之前 之后 现在 目前 当今 如今 眼下 将来 未来 今后 后来 接着 随后 然后 最终 最后 终于 起初 最初 首先 其次 再次 另外 此外 还有 加之 况且 何况 而且 并且 同时 一起 一同 一道 一块儿 共同 各自 互相 相互 彼此 大家 全体 整个 全部 所有 一切 部分 有些 某些 个别 少数 多数 大多 大都 多半 几乎""".split())

# 常用正则
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(https?://|www\.)[^\s]+")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_EMOJI_RE = re.compile(
    r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]"
)
_EXTRA_SPACE_RE = re.compile(r"[ \t\u3000]{2,}")
_SPECIAL_CHAR_RE = re.compile(r"[^\w\u4e00-\u9fff\u3001-\u303f\uff00-\uffef\s,.;:!?\"'()\[\]{}<>~@#$%^&*+=_\-/|]")

# 全角 -> 半角 映射
_FULLWIDTH_MAP = {ord(c): ord(c) - 0xFEE0 for c in
                  "！＂＃＄％＆＇（）＊＋，－．／：；＜＝＞？＠［＼］＾＿｀｛｜｝～０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ"}

_PUNCT_CN = "，。！？；：、“”‘’（）《》【】…—～·"
_PUNCT_HALF = ",.!?;:,\"\"''()<>[]...--~."
# 用于分词时决定是否保留标点


class TextPreprocessor:
    """中文文本预处理流水线。"""

    def __init__(self, keep_stopwords: bool = False,
                 keep_punct: bool = False,
                 remove_html: bool = True,
                 remove_url: bool = True,
                 remove_emoji: bool = True,
                 lower: bool = True,
                 to_halfwidth: bool = True):
        """
        :param keep_stopwords: 分词是否保留停用词
        :param keep_punct:     分词是否保留标点符号
        :param remove_html:    是否去除 HTML 标签
        :param remove_url:     是否去除 URL / 邮箱
        :param remove_emoji:   是否去除表情符号
        :param lower:           英文是否转小写
        :param to_halfwidth:    全角字符是否转半角
        """
        self.keep_stopwords = keep_stopwords
        self.keep_punct = keep_punct
        self.remove_html = remove_html
        self.remove_url = remove_url
        self.remove_emoji = remove_emoji
        self.lower = lower
        self.to_halfwidth = to_halfwidth
        if jieba is None:
            raise RuntimeError("未安装 jieba，请先: pip install jieba")

    # ------------------------------------------------------------------
    def clean_text(self, text: str) -> str:
        """去噪：HTML、URL、邮箱、表情、多余空白、非常见字符。"""
        if not text:
            return ""
        if self.remove_html:
            text = _HTML_TAG_RE.sub(" ", text)
        if self.remove_url:
            text = _URL_RE.sub(" ", text)
            text = _EMAIL_RE.sub(" ", text)
        if self.remove_emoji:
            text = _EMOJI_RE.sub("", text)
        # 非常见特殊符号 -> 空格（保留中文、英文、数字、常见中英文标点）
        text = _SPECIAL_CHAR_RE.sub(" ", text)
        text = _EXTRA_SPACE_RE.sub(" ", text)
        return text.strip()

    def normalize(self, text: str) -> str:
        """标准化：全角转半角、英文小写。"""
        if self.to_halfwidth:
            text = text.translate(_FULLWIDTH_MAP)
            text = text.replace("\u3000", " ")  # 全角空格
        if self.lower:
            text = text.lower()
        return text.strip()

    def segment(self, text: str, keep_stopwords: bool | None = None,
                keep_punct: bool | None = None) -> list[str]:
        """jieba 分词，返回词列表。"""
        ks = self.keep_stopwords if keep_stopwords is None else keep_stopwords
        kp = self.keep_punct if keep_punct is None else keep_punct
        words = [w.strip() for w in jieba.lcut(text) if w.strip()]
        if not kp:
            words = [w for w in words
                     if not (len(w) == 1 and w in _PUNCT_CN + _PUNCT_HALF)]
        if not ks:
            words = [w for w in words if w not in STOPWORDS]
        return words

    def process(self, text: str) -> list[str]:
        """一键流水线：clean -> normalize -> segment。"""
        clean = self.clean_text(text)
        clean = self.normalize(clean)
        return self.segment(clean)

    def process_text(self, text: str) -> str:
        """只做 clean + normalize，返回干净文本（不分词）。"""
        clean = self.clean_text(text)
        return self.normalize(clean)


# 模块级便捷函数
def clean_text(text: str) -> str:
    return TextPreprocessor().clean_text(text)


def normalize(text: str) -> str:
    return TextPreprocessor().normalize(text)


def segment(text: str) -> list[str]:
    return TextPreprocessor().segment(text)


def preprocess(text: str) -> list[str]:
    return TextPreprocessor().process(text)


if __name__ == "__main__":
    import sys

    samples = [
        "这家餐厅味道不错，但上菜太慢！！",
        "https://example.com 商品质量很好，<b>好评</b> 😄",
        "ＨＥＬＬＯ　ＷＯＲＬＤ，这是一条测试。",
        "物流很快，包装也很严实，客服态度好。",
    ]
    for s in samples:
        print(f"原文  : {s}")
        print(f"清洗  : {TextPreprocessor().process_text(s)}")
        print(f"分词  : {preprocess(s)}")
        print("-" * 50)
