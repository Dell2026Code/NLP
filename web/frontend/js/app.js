/* =========================================================
   前端逻辑：调用 Flask 后端 REST API 并渲染结果
   1) 点击"开始分析" → POST /api/analyze → 渲染情感 + 实体高亮 + 实体表
   2) 页面加载     → GET /api/statistics → 加载三张图表
   3) 页面加载     → GET /api/models     → 渲染模型对比表
   ========================================================= */
"use strict";

const ENTITY_NAMES = { PER: "人名", LOC: "地名", ORG: "机构", PRO: "产品", TIM: "时间" };

function esc(s) {
  return String(s).replace(/[&<>"']/g,
    c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function api(url, options) {
  const resp = await fetch(url, options);
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try { msg = (await resp.json()).error || msg; } catch (e) { /* ignore */ }
    throw new Error(msg);
  }
  return resp.json();
}

/* ---------- 1) 文本分析 ---------- */
async function analyze() {
  const text = document.getElementById("input-text").value.trim();
  const method = document.getElementById("method-select").value;
  const btn = document.getElementById("analyze-btn");
  if (!text) { alert("请输入文本"); return; }

  btn.disabled = true;
  btn.textContent = "分析中…";
  const card = document.getElementById("result-card");
  card.hidden = false;
  document.getElementById("sentiment-result").innerHTML =
    '<div class="loading">⏳ 正在分析，请稍候…</div>';
  document.getElementById("entity-original").innerHTML = "";
  document.getElementById("entity-result").innerHTML = "";

  try {
    const data = await api("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, method }),
    });

    // ---- 情感结果 ----
    const s = data.sentiment || {};
    const cls = s.label === "positive" ? "sentiment-positive"
             : s.label === "negative" ? "sentiment-negative"
             : s.label === "neutral"  ? "sentiment-neutral"
             : "sentiment-error";
    const emoji = s.label === "positive" ? "😀"
                : s.label === "negative" ? "😞"
                : s.label === "neutral"  ? "😐" : "⚠️";
    const labelText = s.label === "positive" ? "正面"
                    : s.label === "negative" ? "负面"
                    : s.label === "neutral"  ? "中性" : "不可用";
    let detail = `模型：${s.model || method}`;
    if (s.score !== null && s.score !== undefined) {
      detail += `　|　情感得分：${s.score}`;
    }
    if (s.error) {
      detail = s.error;
    }
    document.getElementById("sentiment-result").innerHTML = `
      <div class="sentiment-box ${cls}">
        <span class="emoji">${emoji}</span>
        <span class="label">${labelText}</span>
        <span class="detail">${esc(detail)}</span>
      </div>`;

    // ---- 实体高亮 ----
    const ents = data.entities || {};
    const marks = [];
    for (const type in ents) {
      for (const ent of ents[type]) {
        if (Array.isArray(ent) && ent.length >= 3) {
          marks.push({ s: ent[1], e: ent[2], type, name: ent[0] });
        }
      }
    }
    marks.sort((a, b) => a.s - b.s);
    let html = "", pos = 0;
    for (const m of marks) {
      if (m.s < pos) continue;  // 跳过重叠区间
      html += esc(text.slice(pos, m.s));
      html += `<span class="ent ent-${m.type}" title="${ENTITY_NAMES[m.type] || m.type}">${esc(text.slice(m.s, m.e))}</span>`;
      pos = m.e;
    }
    html += esc(text.slice(pos));
    document.getElementById("entity-original").innerHTML =
      marks.length ? `<strong>实体标注：</strong><br>${html}` : "";

    // ---- 实体表格 ----
    const rows = marks.slice().sort((a, b) => a.s - b.s);
    if (rows.length) {
      document.getElementById("entity-result").innerHTML = `
        <table>
          <tr><th>实体类型</th><th>实体文本</th><th>起始位置</th><th>结束位置</th></tr>
          ${rows.map(m => `
            <tr>
              <td><span class="tag tag-${m.type}">${ENTITY_NAMES[m.type] || m.type}</span></td>
              <td>${esc(m.name)}</td>
              <td>${m.s}</td>
              <td>${m.e}</td>
            </tr>`).join("")}
        </table>`;
    } else {
      document.getElementById("entity-result").innerHTML =
        '<p class="hint">未识别到人名/地名/机构/产品/时间实体。</p>';
    }
  } catch (err) {
    document.getElementById("sentiment-result").innerHTML = `
      <div class="sentiment-box sentiment-error">
        <span class="emoji">⚠️</span>
        <span class="label">出错</span>
        <span class="detail">${esc(err.message)}</span>
      </div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "开始分析";
  }
}

/* ---------- 2) 加载数据概览图表 ---------- */
async function loadStatistics() {
  const area = document.getElementById("figure-area");
  try {
    const data = await api("/api/statistics");
    if (!data.figures || !data.figures.length) {
      area.innerHTML = '<p class="hint">暂无图表。</p>';
      return;
    }
    const titles = {
      "wordcloud.png": "评论词云",
      "sentiment_distribution.png": "情感分布",
      "entity_statistics.png": "实体类型统计",
    };
    area.innerHTML = data.figures.map(u => `
      <div class="figure-item">
        <img src="${esc(u)}" alt="${esc(u)}">
        <div class="cap">${titles[u.split("/").pop()] || esc(u)}</div>
      </div>`).join("");
  } catch (err) {
    area.innerHTML = `<p class="hint">图表加载失败：${esc(err.message)}</p>`;
  }
}

/* ---------- 3) 加载模型对比表 ---------- */
function renderCompare(rows, title) {
  if (!rows.length) return "";
  const accs = rows.map(r => r.acc).filter(a => a !== null && a !== undefined);
  const bestAcc = accs.length ? Math.max(...accs) : null;
  const bestF1 = Math.max(...rows.map(r => r.f1));
  return `
    <h3 class="sub-head">${title}</h3>
    <table>
      <tr><th>模型 / 方法</th><th>准确率</th><th>宏平均 F1</th></tr>
      ${rows.map(r => `
        <tr>
          <td>${esc(r.name)}</td>
          <td class="${r.acc === bestAcc ? "best" : ""}">${r.acc == null ? "—" : r.acc.toFixed(4)}</td>
          <td class="${r.f1 === bestF1 ? "best" : ""}">${r.f1.toFixed(4)}</td>
        </tr>`).join("")}
    </table>`;
}

async function loadModels() {
  const area = document.getElementById("model-compare");
  try {
    const data = await api("/api/models");
    const sentiment = data.sentiment || {};
    const ner = data.ner || {};

    const sentRows = [];
    for (const key of ["lexicon", "tfidf_svm", "bert_sentiment"]) {
      if (sentiment[key]) {
        sentRows.push({
          name: { lexicon: "情感词典", tfidf_svm: "TF-IDF + SVM",
                  bert_sentiment: "BERT 微调" }[key] || key,
          acc: sentiment[key].accuracy || 0,
          f1: sentiment[key].macro_f1 || 0,
        });
      }
    }
    const nerRows = [];
    if (ner && ner.overall) {
      nerRows.push({ name: "规则 + jieba（整体）", acc: null,
                     f1: ner.overall.f1 || 0 });
    }
    for (const type of ["PER", "LOC", "ORG", "PRO", "TIM"]) {
      if (ner[type]) {
        nerRows.push({ name: `${ENTITY_NAMES[type]}（${type}）`, acc: null,
                       f1: ner[type].f1 || 0 });
      }
    }

    let html = renderCompare(sentRows, "情感分析");
    html += renderCompare(nerRows, "实体识别（F1）");
    if (!html) {
      html = '<p class="hint">暂无对比数据：请先在项目根运行 python main.py 生成评估结果。</p>';
    }
    if (data.generated_at) {
      html += `<p class="hint" style="margin-top:8px">数据生成时间：${esc(data.generated_at)}</p>`;
    }
    area.innerHTML = html;
  } catch (err) {
    area.innerHTML = `<p class="hint">对比数据加载失败：${esc(err.message)}</p>`;
  }
}

/* ---------- 初始化 ---------- */
document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("analyze-btn").addEventListener("click", analyze);
  loadStatistics();
  loadModels();
});
