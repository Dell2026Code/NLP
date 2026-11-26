# -*- coding: utf-8 -*-
"""
公开数据集下载与统一格式转换脚本。

支持的数据集：
  chnsenti   ChnSentiCorp 酒店评论情感（约7700条，二分类，GitHub 加速代理下载）
  cluener    CLUENER2020 中文细粒度实体识别（train 10748 / dev 1343 / test 1345，
             官方 Google 存储直连下载）
  weibo      weibo_senti_100k 微博情感：官方仅提供百度网盘，需手动下载，
             脚本会给出说明（不影响其他数据集）

下载后统一转换为 {"text": ..., "label": ...} 的 JSONL 格式，
输出到 <output>/processed/ 目录。

用法：
  python scripts/download_data.py                     # 下载全部可自动获取的数据集
  python scripts/download_data.py --dataset chnsenti  # 只下载酒店评论
  python scripts/download_data.py --dataset cluener   # 只下载 NER 数据
  python scripts/download_data.py --output data/raw   # 指定输出目录

说明：
  - 仅使用 Python 标准库，无需额外依赖
  - GitHub 资源自动尝试国内加速代理（ghproxy.net / gh-proxy.com），
    Google 存储资源直连
  - 单个数据集下载失败不影响其他数据集
"""
import argparse
import csv
import io
import json
import os
import time
import urllib.request
import zipfile

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) NLP-course-downloader/1.0"
TIMEOUT = 60
MAX_RETRY = 3
RETRY_DELAY = 3

# GitHub 国内加速代理（依次尝试，全部失败则回退直连）
GITHUB_PROXIES = [
    "https://ghproxy.net/",
    "https://gh-proxy.com/",
    "https://mirror.ghproxy.com/",
    "",  # 最后尝试直连
]

# 数据源 URL
URLS = {
    # GitHub 资源（走加速代理）
    "chnsenti": "https://raw.githubusercontent.com/SophonPlus/ChineseNlpCorpus/master/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv",
    # 官方 Google 存储（国内可直连）
    "cluener": "https://storage.googleapis.com/cluebenchmark/tasks/cluener_public.zip",
}

# weibo_senti_100k：官方数据地址为百度网盘（https://pan.baidu.com/s/1DoQbki3YwqkuwQUOj64R_g），
# 无法脚本自动下载。如需使用，请手动下载后放置于 <output>/weibo_senti_100k.csv。
WEIBO_MANUAL_URL = "https://pan.baidu.com/s/1DoQbki3YwqkuwQUOj64R_g"

# CLUENER 10 类 → 本项目 5 类映射（不映射的类别将被跳过）
CLUENER_MAP = {
    "name": "PER",
    "company": "ORG",
    "organization": "ORG",
    "address": "LOC",
    "scene": "LOC",
    "book": "PRO",
    "game": "PRO",
    "movie": "PRO",
}


def http_get(url: str, use_proxy: bool = True) -> bytes:
    """带代理切换与重试的下载。use_proxy=True 时依次尝试国内加速代理，最后直连。"""
    last_err = None
    sources = GITHUB_PROXIES if use_proxy else [""]
    for proxy in sources:
        full_url = proxy + url if proxy else url
        for attempt in range(1, MAX_RETRY + 1):
            try:
                req = urllib.request.Request(full_url,
                                             headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                    return resp.read()
            except Exception as e:  # noqa: BLE001
                last_err = e
                tag = f"代理 {proxy}" if proxy else "直连"
                print(f"  [重试 {attempt}/{MAX_RETRY}] {tag} 失败: {e}")
                if attempt < MAX_RETRY:
                    time.sleep(RETRY_DELAY)
    raise RuntimeError(f"所有源均下载失败: {url} ({last_err})")


def write_jsonl(path: str, rows: list) -> int:
    """写 JSONL，返回行数。"""
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def process_binary_sentiment_csv(name: str, url: str, out_dir: str) -> None:
    """处理二分类情感 CSV（ChnSentiCorp）：label(1/0) + review。"""
    print(f"[{name}] 下载中 ...")
    raw = http_get(url, use_proxy=True)
    text = raw.decode("utf-8", errors="ignore")
    rows, skipped = [], 0
    for r in csv.DictReader(io.StringIO(text)):
        label = r.get("label", "").strip()
        review = (r.get("review", "") or "").strip()
        if label not in ("0", "1") or not review:
            skipped += 1
            continue
        rows.append({"text": review, "label": "positive" if label == "1" else "negative"})
    out = os.path.join(out_dir, f"{name}_senti.jsonl")
    n = write_jsonl(out, rows)
    print(f"[{name}] 完成: {n} 条 -> {out} (跳过 {skipped} 条)")


def process_cluener_zip(out_dir: str) -> None:
    """处理 CLUENER2020 官方 zip：下载 -> 解压 -> 映射 10 类到 5 类。"""
    print("[cluener] 下载官方数据包 ...")
    raw = http_get(URLS["cluener"], use_proxy=False)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for part in ("train", "dev", "test"):
            fname = f"{part}.json"
            if fname not in zf.namelist():
                print(f"[cluener/{part}] 未找到 {fname}，跳过")
                continue
            items = [json.loads(line) for line in
                     zf.read(fname).decode("utf-8").splitlines()
                     if line.strip()]
            rows, mapped_cnt, skipped_cnt = [], 0, 0
            for item in items:
                text = item.get("text", "")
                raw_label = item.get("label", {}) or {}
                mapped = {}
                # 官方格式：label = {类别: {实体名: [[start, end], ...]}}
                for cls, ent_map in raw_label.items():
                    target = CLUENER_MAP.get(cls)
                    if target is None:
                        if isinstance(ent_map, dict):
                            skipped_cnt += sum(len(v) for v in ent_map.values())
                        continue
                    for ename, offsets in ent_map.items():
                        for off in offsets or []:
                            # 过滤不在文本内的标注，防止脏数据
                            try:
                                s, e = int(off[0]), int(off[1])
                                e += 1  # 官方为闭区间 [start,end]，
                                        # 转为统一半开区间 [start,end)
                            except (ValueError, TypeError, IndexError):
                                continue
                            if 0 <= s < e <= len(text):
                                mapped.setdefault(target, []).append([ename, s, e])
                                mapped_cnt += 1
                if text and mapped:
                    rows.append({"text": text, "label": mapped})
            out = os.path.join(out_dir, f"ner_cluener_{part}.jsonl")
            n = write_jsonl(out, rows)
            print(f"[cluener/{part}] 完成: {n} 条 -> {out} "
                  f"(映射实体 {mapped_cnt} 个, 跳过不可映射实体 {skipped_cnt} 个)")


def process_weibo_manual(out_dir: str) -> None:
    """weibo_senti_100k：官方仅百度网盘，给出手动下载说明。"""
    print("[weibo] weibo_senti_100k 官方数据存放在百度网盘，脚本无法自动下载。")
    print(f"  手动下载地址: {WEIBO_MANUAL_URL}")
    print("  下载后请放置为: " + os.path.join(out_dir, "weibo_senti_100k.csv"))
    print("  （文件格式: 首行 label,review；label 1=正面 0=负面）")
    print("  可运行: python -c \"from scripts import download_data as d; ...\" 或使用内置示例数据替代。")


def main() -> None:
    parser = argparse.ArgumentParser(description="下载公开中文 NLP 数据集并统一格式")
    parser.add_argument("--dataset", choices=["all", "chnsenti", "cluener", "weibo"],
                        default="all", help="要下载的数据集（默认全部可自动获取项）")
    parser.add_argument("--output", default=os.path.join("data", "raw"),
                        help="输出目录（默认 data/raw）")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    os.makedirs(os.path.join(args.output, "processed"), exist_ok=True)

    datasets = ["chnsenti", "cluener"]
    if args.dataset != "all":
        datasets = [args.dataset]

    for ds in datasets:
        try:
            if ds == "chnsenti":
                process_binary_sentiment_csv(
                    "chnsenti", URLS["chnsenti"], os.path.join(args.output, "processed"))
            elif ds == "cluener":
                process_cluener_zip(os.path.join(args.output, "processed"))
            elif ds == "weibo":
                process_weibo_manual(args.output)
        except Exception as e:  # noqa: BLE001
            print(f"[{ds}] 失败（不影响其他数据集）: {e}")

    print("\n全部完成。处理后的统一格式数据位于: "
          + os.path.join(args.output, "processed"))


if __name__ == "__main__":
    main()
