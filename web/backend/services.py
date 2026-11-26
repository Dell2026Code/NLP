# -*- coding: utf-8 -*-
"""
业务服务层：封装对 src 算法模块的调用（模型懒加载 + 进程内缓存）。

服务接口：
  - analyze_sentiment(text, method)   情感分析（lexicon / svm / bert）
  - extract_entities(text)            实体抽取（规则版）
  - get_statistics()                  数据统计图表
  - get_model_comparison()            模型对比指标
"""
from __future__ import annotations

import json
import os
import sys

# Web 后端只做本地模型推理：禁止访问 HuggingFace Hub。
# 内网/代理环境下联网拉取 bert-base-chinese 词表会 502，导致 BERT 静默失效。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# 确保可 import 项目根下的 src 模块（幂等处理）
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class ServiceHub:
    """统一的服务入口：模型实例缓存（进程内只加载一次）。"""

    def __init__(self):
        self._lexicon = None
        self._svm = None
        self._ner = None
        self._bert = None
        self._bert_error = None   # 记录 BERT 加载失败的真实原因，供前端展示

    # ------------------------------------------------------------------
    # 模型懒加载
    # ------------------------------------------------------------------
    def _get_lexicon(self):
        if self._lexicon is None:
            from src.sentiment.lexicon import LexiconSentiment
            self._lexicon = LexiconSentiment()
        return self._lexicon

    def _get_ner(self):
        if self._ner is None:
            from src.ner.rule_ner import RuleNER
            self._ner = RuleNER()
        return self._ner

    def _get_svm(self):
        if self._svm is None:
            from src.sentiment.tfidf_svm import TfidfSVM
            path = os.path.join("outputs", "models", "tfidf_svm.joblib")
            if os.path.exists(path):
                try:
                    self._svm = TfidfSVM.load(path)
                except Exception:  # noqa: BLE001 模型文件损坏等
                    self._svm = None
        return self._svm

    def _get_bert(self):
        # 只尝试一次：失败后保留错误信息并把模型置 None，避免每次请求都重复超时
        if self._bert is None and self._bert_error is None:
            from src.sentiment.bert_sentiment import BertSentiment
            path = os.path.join(ROOT, "outputs", "models", "bert_sentiment")
            if os.path.isdir(path):
                try:
                    # 直接从本地目录加载模型与词表（不联网），见 bert_sentiment.py
                    self._bert = BertSentiment().load(path)
                except Exception as e:  # noqa: BLE001
                    self._bert_error = f"{type(e).__name__}: {e}"
            else:
                self._bert_error = f"未找到本地模型目录：{path}"
        return self._bert

    # ------------------------------------------------------------------
    # 情感分析
    # ------------------------------------------------------------------
    def analyze_sentiment(self, text: str, method: str = "lexicon") -> dict:
        method = (method or "lexicon").strip().lower()
        if method == "lexicon":
            label, score = self._get_lexicon().predict(text)
            return {"label": label, "score": round(score, 4),
                    "method": "lexicon", "model": "情感词典"}
        if method == "svm":
            svm = self._get_svm()
            if svm is None:
                return {"label": None, "score": None, "method": "svm",
                        "model": "TF-IDF + SVM",
                        "error": "SVM 模型未训练：请先在项目根运行 python main.py 生成模型"}
            label = svm.predict(text)
            return {"label": label, "score": None,
                    "method": "svm", "model": "TF-IDF + SVM"}
        if method == "bert":
            try:
                import torch  # noqa: F401
                import transformers  # noqa: F401
            except Exception as e:  # noqa: BLE001 含 torch DLL 加载失败等情况
                return {"label": None, "score": None, "method": "bert",
                        "model": "BERT 微调",
                        "error": f"深度学习环境加载失败：{e}。"
                                 "请用带依赖的虚拟环境启动服务："
                                 ".venv_hanlp/Scripts/python.exe -m web.backend.server"}
            bert = self._get_bert()
            if bert is None:
                return {"label": None, "score": None, "method": "bert",
                        "model": "BERT 微调",
                        "error": "BERT 模型加载失败：" + (self._bert_error or "未知原因")
                                 + "（模型目录：outputs/models/bert_sentiment）"}
            try:
                label = bert.predict(text)
            except Exception as e:  # noqa: BLE001
                return {"label": None, "score": None, "method": "bert",
                        "model": "BERT 微调", "error": f"推理失败: {e}"}
            return {"label": label, "score": None,
                    "method": "bert", "model": "BERT 微调"}
        return {"label": None, "score": None, "method": method,
                "model": method, "error": f"未知模型: {method}"}

    # ------------------------------------------------------------------
    # 实体抽取
    # ------------------------------------------------------------------
    def extract_entities(self, text: str) -> dict:
        return self._get_ner().extract(text)

    # ------------------------------------------------------------------
    # 数据统计图表（复用 src.visualize，输出到 outputs/figures）
    # ------------------------------------------------------------------
    def get_statistics(self) -> dict:
        import src.visualize as viz

        sent_path = os.path.join("data", "sample", "sentiment_sample.jsonl")
        ner_path = os.path.join("data", "sample", "ner_sample.jsonl")
        fig_dir = os.path.join("outputs", "figures")
        required = ["wordcloud.png", "sentiment_distribution.png",
                    "entity_statistics.png"]
        # 若图表尚未生成（或数据更新后），重新生成
        missing = [f for f in required
                   if not os.path.exists(os.path.join(fig_dir, f))]
        if missing:
            font = viz.find_chinese_font()
            viz._setup_matplotlib(font)
            rows = viz.load_jsonl(sent_path)
            viz.plot_wordcloud([r["text"] for r in rows], font)
            viz.plot_sentiment_distribution(rows)
            ner_rows = viz.load_jsonl(ner_path)
            viz.plot_entity_statistics(ner_rows)
        return {"figures": [f"/figures/{f}" for f in required]}

    # ------------------------------------------------------------------
    # 模型对比指标（读 outputs/report/result_summary.json）
    # ------------------------------------------------------------------
    def get_model_comparison(self) -> dict:
        path = os.path.join("outputs", "report", "result_summary.json")
        if not os.path.exists(path):
            return {"sentiment": {}, "ner": {},
                    "note": "尚未运行 main.py，暂无对比数据"}
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return {
            "sentiment": data.get("sentiment", {}),
            "ner": data.get("ner", {}),
            "figures": data.get("figures", []),
            "generated_at": data.get("generated_at", ""),
        }
