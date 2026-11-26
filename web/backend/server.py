# -*- coding: utf-8 -*-
"""
Flask 后端入口：注册 API + 托管前端静态页面。

启动方式（在 NLP 项目根目录）：
  python -m web.backend.server [--port 5000]
"""
from __future__ import annotations

import argparse
import os
import sys

# 确保可 import 项目根下的 src 模块（无论从哪个目录启动）
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)  # 以项目根为工作目录（保证 data/、outputs/ 相对路径可用）

from flask import Flask, send_from_directory  # noqa: E402

from web.backend.api import api  # noqa: E402

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "frontend")
FIG_DIR = os.path.join(ROOT, "outputs", "figures")


def create_app() -> Flask:
    app = Flask(__name__)
    app.register_blueprint(api)

    # 托管前端静态文件
    @app.route("/")
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    # 图表访问（outputs/figures 下的 PNG）
    @app.route("/figures/<path:filename>")
    def figures(filename):
        return send_from_directory(FIG_DIR, filename)

    @app.route("/<path:filename>")
    def static_files(filename):
        return send_from_directory(FRONTEND_DIR, filename)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="NLP 前后端系统 - 后端服务")
    parser.add_argument("--port", type=int, default=5000, help="监听端口")
    parser.add_argument("--debug", action="store_true", help="调试模式")
    args = parser.parse_args()
    app = create_app()
    print(f"* NLP Web 系统启动: http://127.0.0.1:{args.port}")
    print("* 按 Ctrl+C 停止服务")
    app.run(host="127.0.0.1", port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
