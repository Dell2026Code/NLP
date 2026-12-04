# 基于预训练模型的中文文本情感分析与信息抽取系统

> 课程设计项目 | 源码仓库：https://github.com/Dell2026Code/NLP

面向中文评论与新闻文本，实现一条完整的 NLP 处理链路：**文本预处理 → 情感分析（正面 / 负面 / 中性）→ 信息抽取（五类实体）→ 可视化 → 多方法对比实验**，并提供 Flask 前后端 Web 演示系统。

- 情感分析：情感词典、TF-IDF + LinearSVC（Baseline），BERT 微调（进阶）
- 实体识别：规则 + jieba 词性（Baseline），HanLP、BERT + CRF（进阶）
- 可视化：词云、情感分布（柱状图 + 饼图）、实体类型统计、混淆矩阵
- 交互演示：Flask REST API + 原生前端，支持实时分析与模型对比

---

## 1. 功能与实现对照

| 需求 | 实现 | 主要文件 |
|------|------|----------|
| 文本预处理（分词 / 去噪 / 标准化） | jieba 分词 + 正则去噪 + 全半角 / 大小写标准化 | `src/preprocess.py` |
| 情感分析（正 / 负 / 中） | 情感词典、TF-IDF + SVM、BERT 微调三套方案 | `src/sentiment/*.py` |
| 信息抽取（PER / LOC / ORG / PRO / TIM） | 规则 + jieba 词性、HanLP、BERT + CRF 三套方案 | `src/ner/*.py` |
| 结果可视化 | 词云、情感分布、实体类型统计、混淆矩阵 | `src/visualize.py` |
| 对比实验（不少于 2 种方法） | 情感 3 种 + 实体识别 2 种（规则 / HanLP） | `src/evaluate.py` |
| 前后端演示系统 | Flask REST API + 原生前端 | `web/` |

---

## 2. 项目结构

```
NLP/
├── main.py                       # 一键主流程：预处理 → 情感 → NER → 可视化 → 汇总
├── app.py                        # Streamlit 交互演示（可选）
├── scripts/
│   ├── download_data.py          # 公开数据集下载（ChnSentiCorp / CLUENER2020）
│   ├── generate_sample_data.py   # 生成内置示例数据（离线可跑）
│   ├── eval_bert.py              # BERT 模型在统一测试集上评估
│   ├── eval_hanlp.py             # HanLP 实体识别评估
│   └── make_ppt.py               # 生成答辩 PPT
├── src/
│   ├── preprocess.py             # 文本清洗与分词
│   ├── visualize.py              # 图表生成
│   ├── evaluate.py               # 汇总各模型结果 → comparison.md
│   ├── sentiment/
│   │   ├── lexicon.py            # 情感词典（否定词翻转 + 程度副词加权）
│   │   ├── tfidf_svm.py          # TF-IDF(1-2gram) + LinearSVC
│   │   └── bert_sentiment.py     # bert-base-chinese 微调 / 推理
│   └── ner/
│       ├── rule_ner.py           # 规则 + jieba 词性 + 时间 / 产品正则
│       ├── hanlp_ner.py          # HanLP 封装（进阶）
│       └── bert_crf.py           # BERT + CRF 序列标注（进阶）
├── web/
│   ├── backend/
│   │   ├── server.py             # Flask 入口
│   │   ├── api.py                # REST API 路由
│   │   └── services.py           # 业务层（模型懒加载 + 缓存）
│   └── frontend/
│       ├── index.html
│       ├── css/style.css
│       └── js/app.js
├── data/                         # 本地生成 / 下载，不纳入版本管理
│   ├── sample/                   # 示例数据：情感 150 条 / NER 30 条
│   └── raw/processed/            # ChnSentiCorp、CLUENER2020 统一 JSONL
└── outputs/                      # 运行产物，可安全删除后重跑
    ├── figures/                  # 词云 / 情感分布 / 实体统计 / 混淆矩阵
    ├── models/                   # tfidf_svm.joblib、bert_sentiment/
    └── report/                   # 指标 JSON、result_summary.json、comparison.md
```

`data/` 和 `outputs/` 已加入 `.gitignore`，克隆后需按第 4 节生成或下载数据。

---

## 3. 环境依赖

实测环境：Windows 10/11、Python 3.11.9。

```bash
# 基础依赖（离线跑通词典 / SVM / 规则 NER / 可视化 / Web 基础功能）
pip install jieba numpy pandas scikit-learn matplotlib wordcloud flask
```

进阶依赖按需安装：

```bash
# BERT 情感分析 / BERT + CRF（无 GPU 时建议 CPU 版 torch）
pip install torch transformers
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install pytorch-crf

# HanLP 实体识别（建议独立虚拟环境，避免 transformers 版本冲突）
pip install hanlp jieba

# Streamlit 交互界面（可选）
pip install streamlit
```

国内加速可加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。下载 HuggingFace 模型可设置 `HF_ENDPOINT=https://hf-mirror.com`。

> 运行 Web 服务或 BERT 相关脚本时，请使用包含 `torch` 的虚拟环境；仅装基础依赖的系统 Python 会导致 BERT 选项不可用。

---

## 4. 快速开始

### 4.1 准备数据

```bash
# 方式一：生成内置示例数据（无需联网，开箱即跑）
python scripts/generate_sample_data.py

# 方式二：下载公开数据集并转换为统一 JSONL
python scripts/download_data.py --output data/raw
```

示例数据为 150 条情感样本（正 / 负 / 中各 50）和 30 条实体样本，仅用于流程演示，**指标不具代表性**；写实验报告请使用公开数据集。

### 4.2 一键运行完整流程

```bash
# 示例数据（分钟级，验证流程连通性）
python main.py

# 主实验（推荐，使用公开数据集）
python main.py --data data/raw/processed/chnsenti_senti.jsonl \
               --ner-data data/raw/processed/ner_cluener_dev.jsonl

# 未安装 matplotlib 时跳过可视化
python main.py --no-viz
```

执行顺序：`0 数据加载 → 1 预处理 → 2 情感词典 → 3 TF-IDF + SVM → 4 规则 NER → 5 可视化 → 6 结果汇总`。

| 参数 | 说明 |
|------|------|
| `--data` | 情感数据 JSONL，默认 `data/sample/sentiment_sample.jsonl` |
| `--ner-data` | 实体数据 JSONL，默认 `data/sample/ner_sample.jsonl` |
| `--no-viz` | 跳过可视化步骤 |

注意：`--ner-data` 请使用 `ner_cluener_dev.jsonl`，不要用训练集评估（指标会虚高）。

### 4.3 各模块单独运行

```bash
python -m src.preprocess
python -m src.sentiment.lexicon --data data/raw/processed/chnsenti_senti.jsonl
python -m src.sentiment.lexicon --text "这家餐厅味道不错，但上菜太慢"
python -m src.sentiment.tfidf_svm --train data/raw/processed/chnsenti_senti.jsonl --split 0.8
python -m src.ner.rule_ner --data data/raw/processed/ner_cluener_dev.jsonl
python -m src.ner.rule_ner --text "张三在北京的华为公司工作，2023年发布了新产品Mate 60"
python -m src.visualize
python -m src.evaluate
```

### 4.4 进阶模型

```bash
# BERT 微调训练（CPU 约 35–60 分钟 / epoch）
python -m src.sentiment.bert_sentiment \
  --train data/raw/processed/chnsenti_senti_train6211.jsonl \
  --dev data/raw/processed/chnsenti_senti.jsonl \
  --epochs 1 --batch_size 32 --model outputs/models/bert_sentiment

# BERT 单句推理
python -m src.sentiment.bert_sentiment --text "这家餐厅味道不错" \
  --model outputs/models/bert_sentiment

# 统一测试集评估 BERT → outputs/report/bert_sentiment_result.json
python scripts/eval_bert.py

# HanLP 实体识别（需 hanlp 环境）
python scripts/eval_hanlp.py --text "张三在北京的华为公司工作"
python scripts/eval_hanlp.py --data data/raw/processed/ner_cluener_dev.jsonl

# BERT + CRF 实体识别
python -m src.ner.bert_crf --train data/raw/processed/ner_cluener_train.jsonl \
  --dev data/raw/processed/ner_cluener_dev.jsonl --epochs 3
```

生成各模型结果 JSON 后，执行 `python -m src.evaluate` 即可自动更新 `outputs/report/comparison.md`。

---

## 5. Web 演示系统

Flask 后端提供 REST API，原生前端实现实时分析。启动前建议先运行 `python main.py`，以生成 SVM 模型与统计图。

```bash
python -m web.backend.server              # 默认 http://127.0.0.1:5000
python -m web.backend.server --port 5001  # 端口冲突时换端口
```

浏览器打开 `http://127.0.0.1:5000`，可以：

- 输入文本并选择情感模型（词典 / TF-IDF + SVM / BERT）
- 查看情感结果卡片（正面 / 负面 / 中性）
- 查看五类实体高亮标注与明细表（人名 / 地名 / 机构 / 产品 / 时间）
- 查看词云、情感分布、实体类型统计与模型对比表

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/analyze` | POST | 文本分析（情感 + 实体） |
| `/api/statistics` | GET | 图表 URL 列表 |
| `/api/models` | GET | 模型对比指标 |
| `/api/health` | GET | 健康检查 |

BERT 推理已改为离线加载本地模型目录（`HF_HUB_OFFLINE=1`）。若未训练 BERT，该选项会返回明确错误，其余模型不受影响。

Streamlit 版（可选）：

```bash
streamlit run app.py
```

---

## 6. 实验设计与结果

### 6.1 对比方案与评估口径

| 任务 | Baseline | 进阶方案 |
|------|----------|----------|
| 情感分析 | 情感词典打分、TF-IDF + LinearSVC | BERT 微调（bert-base-chinese） |
| 实体识别 | 规则 + jieba 词性标注 | HanLP、BERT + CRF |

三个情感模型统一使用 `split_train_test(rows, 0.8, seed=42)`，测试集为同一批 1554 条样本；实体识别为实体级精确匹配（类型、文本、字符区间完全一致），数据为 CLUENER 验证集 1207 条 / 2392 个实体。

### 6.2 情感分析结果

| 模型 | 准确率 | 宏平均 F1 |
|------|-------:|----------:|
| 情感词典（Baseline 1） | 0.7162 | 0.4835 |
| TF-IDF + SVM（Baseline 2） | 0.8912 | 0.8727 |
| BERT 微调（进阶） | 0.8945 | 0.8795 |

排序符合预期：无监督词典法 < 有监督机器学习 < 预训练模型，差距主要体现在转折、反讽等复杂句式与隐含情感的理解上。

### 6.3 实体识别结果（规则 + jieba 词性）

| 类型 | 精确率 | 召回率 | F1 |
|------|-------:|-------:|---:|
| 整体 | 0.2010 | 0.2295 | 0.2143 |
| PER 人名 | 0.2699 | 0.5914 | 0.3706 |
| LOC 地名 | 0.1965 | 0.3282 | 0.2458 |
| ORG 机构名 | 0.3793 | 0.0738 | 0.1236 |
| PRO 产品名 | 0.0952 | 0.0467 | 0.0626 |

规则法对常见人名 / 地名较敏感，机构名与产品名等复合结构识别偏弱。加入 HanLP 结果后重跑 `src/evaluate.py`，对比表会自动增加对应行。

---

## 7. 数据格式

所有数据统一为 JSONL，每行一条样本。

情感分析：

```json
{"text": "这家餐厅味道不错，但上菜太慢", "label": "positive"}
```

`label` 取值为 `positive` / `negative` / `neutral`。

实体识别：

```json
{"text": "张三在北京的华为公司工作，2023年发布了新产品Mate 60",
 "label": {"PER": [["张三", 0, 2]], "LOC": [["北京", 3, 5]],
           "ORG": [["华为", 6, 8]], "TIM": [["2023年", 13, 18]],
           "PRO": [["Mate 60", 24, 31]]}}
```

每个实体表示为 `[实体文本, 起始字符下标, 结束字符下标]`，区间为半开区间 `[start, end)`。实体类型：`PER` 人名、`LOC` 地名、`ORG` 机构名、`PRO` 产品名、`TIM` 时间。

---

## 8. 输出产物

| 路径 | 内容 |
|------|------|
| `outputs/figures/wordcloud.png` | 评论高频词词云 |
| `outputs/figures/sentiment_distribution.png` | 情感分布（柱状图 + 饼图） |
| `outputs/figures/entity_statistics.png` | 实体类型统计 |
| `outputs/figures/confusion_matrix.png` | 情感分类混淆矩阵 |
| `outputs/models/tfidf_svm.joblib` | SVM 模型（Web 的 SVM 选项依赖） |
| `outputs/models/bert_sentiment/` | BERT 模型（Web 的 BERT 选项依赖） |
| `outputs/report/*.json` | 各模型指标与错误案例 |
| `outputs/report/result_summary.json` | 主流程指标汇总 |
| `outputs/report/comparison.md` | 自动生成的模型对比表 |

产物文件名固定，重跑会覆盖。需要保留旧结果请先备份 `outputs/`。

---

## 9. 已知局限

1. **中性类缺少真实样本**：ChnSentiCorp 仅含正 / 负两类，主实验实际为二分类；三分类能力在自建 150 条示例集上验证（词典法中性类召回 49/50）。情感分布图中中性为 0 属数据原因。
2. **TIM 类无评估数据**：CLUENER2020 不含时间标注，故规则版 TIM 指标为 0；示例集上规则版 TIM 的 F1 为 0.6857。
3. `data/raw/processed/ner_cluener_test.jsonl` 为空文件，不可用于评估。
4. BERT 训练产生的 `checkpoint-*` 每个约 1.17 GB，训练后可删除，不影响推理。
5. 中文图表字体自动探测（优先微软雅黑），跨机器缺失字体时可用 `python -m src.visualize --font <字体路径>` 指定。

---

## 10. 常见问题

**Q：运行报 `ModuleNotFoundError: jieba / sklearn / ...`？**
安装第 3 节的基础依赖，或检查解释器是否选成了未装依赖的 Python。

**Q：`main.py` 跑出来 SVM 只有 0.5？**
默认使用 150 条示例数据（测试集仅 30 条），属正常现象。请按 4.2 节用公开数据集运行。

**Q：Web 页面 BERT 选项报错或一直“分析中”？**
确认使用含 `torch` 的解释器启动服务，并检查 `outputs/models/bert_sentiment/` 是否存在；接口会返回具体错误便于排查。

**Q：HanLP 首次运行很慢？**
首次需下载分词与 NER 模型（数百 MB，缓存于 `~/.hanlp`），设置 `HANLP_HOME` 可更换缓存目录。

**Q：下载数据集失败？**
`scripts/download_data.py` 内置多镜像重试；项目自带示例数据，不影响流程演示。weibo_senti_100k 官方仅提供百度网盘，需手动下载。

**Q：`comparison.md` 中没有 HanLP / BERT+CRF？**
对应结果 JSON 尚未生成。生成后重跑 `python -m src.evaluate` 即会自动纳入。

---

完整实验报告、答辩 PPT 与上传说明见课程提交目录中的 `实验报告.md`、`答辩PPT.pptx`、`说明文档.md`。
