# -*- coding: utf-8 -*-
"""
情感分析 Baseline：情感词典打分法（无监督，不依赖标注数据）。

核心机制：
  1. 情感词典：正面词 +1、负面词 -1
  2. 否定词翻转："不满意"、"不好" 等将极性反转
  3. 程度副词加权："非常/太/特别" 2.0x，"很/比较" 1.5x，"稍微/有点" 0.5x
  4. 总分 > 0 -> positive，< 0 -> negative，== 0 -> neutral

支持加载外部情感词典（如大连理工大学情感词汇本体库）：
  每行格式： word<tab>polarity    (polarity: 1 正面 / -1 负面 / 0 中性)
          或 word,pos | word,neg

用法：
  python -m src.sentiment.lexicon --data data/sample/sentiment_sample.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# 允许直接运行 src 下的模块（python -m src.sentiment.lexicon 无需此行）
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

try:
    import jieba
    jieba.setLogLevel(60)
except ImportError:  # pragma: no cover
    jieba = None

try:
    from sklearn.metrics import accuracy_score, f1_score, classification_report
except ImportError:  # pragma: no cover
    accuracy_score = f1_score = classification_report = None

# ---------------------------------------------------------------------------
# 内置情感词典
# ---------------------------------------------------------------------------
POS_WORDS = """好 棒 赞 优秀 出色 满意 喜欢 爱 好评 给力 舒服 美味 可口 鲜美 细腻 实惠
划算 超值 惊喜 开心 高兴 愉快 舒适 整洁 干净 温馨 贴心 周到 热情 耐心 专业 快捷 迅速
方便 流畅 稳定 清晰 漂亮 时尚 精致 大气 结实 耐用 靠谱 值得 推荐 物美价廉 性价比
回味无穷 流连忘返 赞不绝口 宾至如归 爱不释手 耳目一新 物超所值 口碑 服务好 效果好
体验好 手感好 音质好 画质好 续航 功能强大 简单易用 操作方便 做工精细 用料扎实
味道正宗 汤鲜味美 皮脆肉嫩 香甜可口 营养丰富 新鲜 甜 脆 嫩 香 鲜 爽口 入味 软糯
劲道 浓郁 醇厚 丝滑 顺滑 可靠 放心 安心 省心 省事 高效 带劲 过瘾 痛快 尽兴 称心
如愿 满足 欣慰 自豪 幸运 好运 顺利 成功 进步 提高 提升 改善 优化 增强 完善 成熟
安全 卫生 健康 环保 节能 省电 轻盈 轻便 便携 小巧 迷你 典雅 豪华 气派 档次 格调
经典 流行 潮流 先进 智能 智慧 创新 突破 领先 卓越 顶尖 一流 上乘 优质 精品 高端
高级 上档次 有面子 诚信 守信 实在 厚道 大方 热心 物有所值 童叟无欺 心动 惊艳 震撼
感人 励志 治愈 温暖 甜蜜 幸福 美满 和谐 团结 积极 乐观 正能量 好评如潮 回头客 复购
回购 安利 种草 不错 好吃 好喝 好用 好看 值 神速 麻利 及时 准时 到位 认真 负责
细致 用心 良心 便宜 经济 划算 地道 对味 分量足 足量 服务棒 体验佳 省时 省力""".split()

NEG_WORDS = """差 烂 糟糕 失望 讨厌 恶心 难吃 难喝 难闻 难用 卡顿 闪退 死机 黑屏 发热
烫手 耗电 费电 掉电 缩水 掉色 褪色 起球 变形 破损 开裂 断裂 生锈 发霉 异味 臭味 馊
酸 苦 涩 咸 腻 油腻 齁 辣 呛 寡淡 没味 夹生 糊 焦 硬 老 柴 腥 膻 冰凉 脏 乱 吵 噪音
刺耳 难听 枯燥 乏味 无聊 拖沓 冗长 啰嗦 空洞 肤浅 低俗 庸俗 粗制滥造 偷工减料
以次充好 缺斤少两 假冒 伪劣 山寨 盗版 侵权 欺诈 欺骗 忽悠 套路 坑 宰客 漫天要价
坐地起价 虚高 昂贵 太贵 不值 亏 赔 浪费 白费 失败 落后 过时 陈旧 老土 俗气 难看
丑陋 粗糙 毛糙 劣质 次品 瑕疵 缺陷 问题 毛病 故障 失灵 不准 不灵 别扭 难操作 复杂
繁琐 麻烦 费劲 费力 费时 耗时 拖延 推诿 扯皮 敷衍 搪塞 糊弄 态度差 恶劣 蛮横 粗暴
无礼 傲慢 冷漠 冷冰冰 爱答不理 不耐烦 吵架 争执 冲突 纠纷 投诉 差评 后悔 糟心 闹心
心烦 郁闷 憋屈 委屈 生气 愤怒 恼火 火大 恨 憎 嫌 烦 厌 腻 累 疲惫 劳累 酸痛 难受
不适 不舒服 头疼 头晕 呕吐 腹泻 过敏 副作用 危险 隐患 风险 不安全 不卫生 脏乱差
一塌糊涂 不堪入目 惨不忍睹 大失所望 事与愿违 适得其反 弄巧成拙 画蛇添足 多此一举
得不偿失 坑人 虚假宣传 缺德 黑心 慢 太慢 差劲 很差 不行 拉胯 翻车 骗人 假货 水货
踩雷 迟到 不准时 效率低 服务差 不好吃 口感差 不新鲜 变质 过期 贵 拥挤 嘈杂 等太久
性价比低 掉链子 出问题 质量差 做工差 敷衍 态度差 响应慢 乱收费""".split()

# 否定词：紧邻情感词时翻转极性
NEGATORS = """不 没 没有 无 非 莫 勿 别 甭 未 不曾 尚未 不再 不太 不怎么 毫不 毫无
并非 未曾 不是 无法 难以 难 白 空 徒""".split()

# 程度副词：强度加权系数
DEGREE_HIGH = """非常 特别 极其 极为 十分 相当 格外 分外 太 超 超级 无比 万分 尤其
异常 极端 最 顶 极 特""".split()          # 2.0x
DEGREE_MID = """很 挺 颇 蛮 比较 较为 更 更加 越 越发 好 真 真的 的确 确实 实在
委实 相当""".split()                      # 1.5x
DEGREE_LOW = """稍微 稍 略微 略 有点 有点儿 有些 些许 几乎 勉强 尚可""".split()  # 0.5x


class LexiconSentiment:
    """基于情感词典的中文情感分类器。"""

    def __init__(self, pos_words: list | None = None,
                 neg_words: list | None = None):
        self.polarity: dict[str, float] = {}
        for w in (pos_words if pos_words is not None else POS_WORDS):
            self.polarity[w] = 1.0
        for w in (neg_words if neg_words is not None else NEG_WORDS):
            self.polarity[w] = -1.0
        self.negators = set(NEGATORS)
        self.degree_high = {w: 2.0 for w in DEGREE_HIGH}
        self.degree_mid = {w: 1.5 for w in DEGREE_MID}
        self.degree_low = {w: 0.5 for w in DEGREE_LOW}
        if jieba is None:
            raise RuntimeError("未安装 jieba，请先: pip install jieba")

    # ------------------------------------------------------------------
    def add_lexicon_from_file(self, path: str) -> int:
        """
        加载外部情感词典。每行格式：
          word<TAB>1|-1|0     （极性）
          word,pos / word,neg （词性写法）
        返回新增词条数。
        """
        added = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.replace(",", "\t").split("\t")
                if len(parts) < 2:
                    continue
                word, pol = parts[0].strip(), parts[1].strip().lower()
                if pol in ("1", "pos", "positive", "正"):
                    self.polarity[word] = 1.0
                    added += 1
                elif pol in ("-1", "neg", "negative", "负"):
                    self.polarity[word] = -1.0
                    added += 1
                elif pol in ("0", "neutral", "中"):
                    self.polarity[word] = 0.0
                    added += 1
        return added

    # ------------------------------------------------------------------
    def score_text(self, text: str) -> float:
        """对一段文本打分。正分倾向正面，负分倾向负面。"""
        words = [w for w in jieba.lcut(text) if w.strip()]
        score = 0.0
        for i, w in enumerate(words):
            pol = self.polarity.get(w, 0.0)
            if pol == 0.0:
                continue
            factor = 1.0
            prev = words[i - 1] if i > 0 else ""
            prev2 = words[i - 2] if i > 1 else ""
            # 程度副词判断
            in_high = prev in self.degree_high
            in_mid = prev in self.degree_mid
            in_low = prev in self.degree_low
            is_degree = in_high or in_mid or in_low
            # 否定词翻转：
            #   a) 紧邻前词为否定词，如"不好"
            #   b) "否定词 + 程度副词 + 情感词"，如"不是很满意"
            if prev in self.negators:
                factor *= -1.0
            elif is_degree and prev2 in self.negators:
                factor *= -1.0
            # 程度副词加权：紧邻前词
            if in_high:
                factor *= self.degree_high[prev]
            elif in_mid:
                factor *= self.degree_mid[prev]
            elif in_low:
                factor *= self.degree_low[prev]
            score += pol * factor
        return score

    def predict(self, text: str) -> tuple[str, float]:
        """返回 (标签, 分数)。标签: positive / negative / neutral。"""
        s = self.score_text(text)
        if s > 0:
            return "positive", s
        if s < 0:
            return "negative", s
        return "neutral", s

    # ------------------------------------------------------------------
    def evaluate(self, data_path: str) -> dict:
        """在标注数据（JSONL: {"text","label"}）上评估，返回指标与错误样本。"""
        texts, y_true, y_pred = [], [], []
        errors = []
        with open(data_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                texts.append(obj["text"])
                y_true.append(obj["label"])
                pred, score = self.predict(obj["text"])
                y_pred.append(pred)
                if pred != obj["label"]:
                    errors.append({"text": obj["text"], "true": obj["label"],
                                   "pred": pred, "score": round(score, 3)})
        result = {
            "model": "lexicon",
            "n": len(y_true),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro",
                                       zero_division=0)),
            "report": classification_report(y_true, y_pred, zero_division=0)
            if classification_report else "",
            "error_cases": errors[:20],
        }
        return result


def _load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="情感词典 Baseline 训练与评估")
    parser.add_argument("--data", default=os.path.join("data", "sample",
                                                       "sentiment_sample.jsonl"),
                        help="标注数据 JSONL 路径")
    parser.add_argument("--lexicon", default=None,
                        help="外部情感词典文件路径（可选）")
    parser.add_argument("--text", default=None,
                        help="对单条文本直接预测（调试用）")
    args = parser.parse_args()

    model = LexiconSentiment()
    if args.lexicon:
        n = model.add_lexicon_from_file(args.lexicon)
        print(f"已加载外部词典 {n} 条")

    if args.text:
        label, score = model.predict(args.text)
        print(f"文本: {args.text}")
        print(f"结果: {label}  (score={score:.3f})")
        return

    result = model.evaluate(args.data)
    print(f"样本数        : {result['n']}")
    print(f"准确率 Accuracy: {result['accuracy']:.4f}")
    print(f"宏平均 F1      : {result['macro_f1']:.4f}")
    if result["report"]:
        print("\n分类报告:")
        print(result["report"])
    print(f"\n错误案例（前 {len(result['error_cases'])} 个）:")
    for e in result["error_cases"]:
        print(f"  text={e['text']!r}  true={e['true']}  pred={e['pred']}  score={e['score']}")

    # 输出评估结果供实验报告使用
    out_dir = os.path.join("outputs", "report")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "lexicon_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in result.items() if k != "report"},
                  f, ensure_ascii=False, indent=2)
    print(f"\n评估结果已保存: {out_path}")


if __name__ == "__main__":
    main()
