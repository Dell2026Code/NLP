# -*- coding: utf-8 -*-
"""
REST API 路由定义（Flask Blueprint）。

接口：
  POST /api/analyze       情感分析 + 实体抽取
  GET  /api/statistics    数据统计图表
  GET  /api/models        模型对比指标
  GET  /api/health        健康检查
"""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from web.backend.services import ServiceHub

api = Blueprint("api", __name__)
hub = ServiceHub()  # 全局单例：模型只加载一次


@api.route("/api/analyze", methods=["POST"])
def analyze():
    """输入文本 + 模型选择 → 情感结果 + 实体列表。"""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    method = (data.get("method") or "lexicon").strip().lower()
    if not text:
        return jsonify({"error": "请输入文本"}), 400
    try:
        sentiment = hub.analyze_sentiment(text, method)
        entities = hub.extract_entities(text)
        return jsonify({"sentiment": sentiment, "entities": entities})
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"分析失败: {e}"}), 500


@api.route("/api/statistics", methods=["GET"])
def statistics():
    """返回图表 URL 列表（词云、情感分布、实体统计）。"""
    try:
        return jsonify(hub.get_statistics())
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"生成图表失败: {e}"}), 500


@api.route("/api/models", methods=["GET"])
def models():
    """返回模型对比指标（读 result_summary.json）。"""
    try:
        return jsonify(hub.get_model_comparison())
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"读取对比数据失败: {e}"}), 500


@api.route("/api/health", methods=["GET"])
def health():
    """健康检查：确认服务在线。"""
    return jsonify({"status": "ok", "service": "NLP Web Backend"})
