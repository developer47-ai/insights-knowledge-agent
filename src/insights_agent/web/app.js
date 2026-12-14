"use strict";

const $ = (sel) => document.querySelector(sel);
const messagesEl = $("#messages");
const evidenceList = $("#evidenceList");
const form = $("#askForm");
const input = $("#question");
const askBtn = $("#askBtn");
const history = [];
let busy = false;
let sourcesCache = [];

const PROV = {
  native: ["Exact chart data", "Numbers read from the chart data stored in the file"],
  table: ["Table", "A table in the file"],
  vision: ["AI-read chart (approximate)", "Numbers read from the chart image by a vision model: check the original"],
};

// ---------- safe, minimal markdown ----------
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function inline(s) {
  return s
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*(?!\s)(.+?)\*(?!\*)/g, "$1<em>$2</em>")
    .replace(/\[(\d+(?:\s*[,;]\s*\d+)*)\]/g, (_, nums) =>
      nums.split(/[,;]\s*/).map((n) => `<button type="button" class="cite" data-n="${n.trim()}" aria-label="Source ${n.trim()}">${n.trim()}</button>`).join(""));
}
function renderTable(lines) {
  const rows = lines.filter((l) => !/^\|\s*:?-{2,}/.test(l.trim())).map((l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  if (!rows.length) return "";
  const [head, ...body] = rows;
  return "<table><thead><tr>" + head.map((c) => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>" +
    body.map((r) => "<tr>" + r.map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>").join("") + "</tbody></table>";
}
function markdown(src) {
  // some models cite like 【5】 or 【1†L62-L66】; show them as normal citations
  src = String(src).replace(/【\s*(\d+)[^】]*】/g, "[$1]");
  const lines = esc(src).split("\n");
  let html = "", para = [], list = null, table = [];
  const flushPara = () => { if (para.length) { html += `<p>${inline(para.join(" "))}</p>`; para = []; } };
  const flushList = () => { if (list) { html += `<${list.type}>` + list.items.map((i) => `<li>${inline(i)}</li>`).join("") + `</${list.type}>`; list = null; } };
  const flushTable = () => { if (table.length) { html += renderTable(table); table = []; } };
  for (const raw of lines) {
    const line = raw.trim();
    if (line.startsWith("|")) { flushPara(); flushList(); table.push(line); continue; }
    flushTable();
    let m;
    if (!line) { flushPara(); flushList(); continue; }
    if ((m = line.match(/^#{1,4}\s+(.*)/))) { flushPara(); flushList(); html += `<p><strong>${inline(m[1])}</strong></p>`; continue; }
    if ((m = line.match(/^(?:[-*•])\s+(.*)/))) { flushPara(); if (!list || list.type !== "ul") { flushList(); list = { type: "ul", items: [] }; } list.items.push(m[1]); continue; }
    if ((m = line.match(/^\d+[.)]\s+(.*)/))) { flushPara(); if (!list || list.type !== "ol") { flushList(); list = { type: "ol", items: [] }; } list.items.push(m[1]); continue; }
    flushList();
    para.push(line);
  }
  flushPara(); flushList(); flushTable();
  return html;
}

// ---------- status & sources ----------
async function pollStatus() {
  const banner = $("#statusBanner");
  try {
    const r = await fetch("/api/status");
    const s = await r.json();
    if (s.status === "ready") {
      banner.hidden = true;
      loadSources();
      return;
    }
    banner.hidden = false;
    banner.classList.toggle("error", s.status === "error");
    banner.textContent = s.status === "error"
      ? `The app could not start: ${s.message}`
      : `Getting ready: ${s.message || "loading"}… (this takes about a minute after the app wakes up)`;
  } catch {
    banner.hidden = false;
    banner.textContent = "Connecting…";
  }
  setTimeout(pollStatus, 3000);
}

async function loadSources() {
  const r = await fetch("/api/sources");
  if (!r.ok) return;
  sourcesCache = await r.json();
  $("#sourceCards").innerHTML = sourcesCache.map((s) => `
    <div class="source-card">
      <strong>${esc(s.short_name)}</strong>
      <span>${esc(s.publisher)} · ${esc(s.year)}</span><br>
      <span class="badge">${esc(s.format.toUpperCase())}</span>
      <span class="badge">${s.kind === "zenodo" ? "via Zenodo API" : "direct link"}</span>
    </div>`).join("");
}

function showSources() {
  $("#sourcesBody").innerHTML = sourcesCache.map((s) => `
    <div class="src-row">
      <strong>${esc(s.title)}</strong><br>
      ${esc(s.publisher)} · ${esc(s.year)} · ${esc(s.format.toUpperCase())} · fetched ${esc((s.fetched_at || "").replace("T", " "))}
      <div class="kv">Source: ${s.kind === "zenodo" ? `Zenodo record <a href="${esc(s.landing_url)}" target="_blank" rel="noopener">${esc(s.record)}</a>${s.doi ? ` (DOI ${esc(s.doi)})` : ""}, file “${esc(s.file)}”` : `<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.url)}</a>`}</div>
      <div class="kv">Extracted: ${esc(s.units)} ${s.format === "pptx" ? "slides" : s.format === "pdf" ? "pages" : "questions/sections"} ·
        ${esc(s.charts_native)} charts read from file data · ${esc(s.tables)} tables · ${esc(s.charts_vision)} charts read from images by AI</div>
      <div class="kv">SHA-256 ${esc((s.sha256 || "").slice(0, 16))}… · ${(s.size / 1e6).toFixed(1)} MB${s.license ? ` · licence ${esc(s.license)}` : ""}</div>
    </div>`).join("");
  $("#sourcesDialog").showModal();
}

// ---------- evidence ----------
function renderEvidence(bot) {
  const items = bot._evidence || [];
  const cited = new Set(bot._cited || []);
  document.querySelectorAll(".msg-bot.selected").forEach((el) => el.classList.remove("selected"));
  bot.classList.add("selected");
  $("#evidenceHint").textContent = items.length
    ? (bot._notFound ? "Closest material the agent found (it does not answer the question):" : "Passages given to the model for this answer. Cited ones are marked on the left.")
    : "Nothing was looked up for this message. Ask a question about the research to see its sources here.";
  evidenceList.innerHTML = items.map((e) => {
    const provs = (e.chart_provenance || []).map((p) => `<span class="prov ${p}" title="${esc(PROV[p][1])}">${esc(PROV[p][0])}</span>`).join("");
    const isCited = cited.has(e.n);
    return `
    <article class="ev ${isCited ? "cited" : ""}" id="ev-${bot.dataset.id}-${e.n}">
      <div class="ev-top"><span class="ev-n">[${e.n}]</span><span class="ev-src">${esc(e.source)}</span>
        ${!isCited && !bot._notFound && bot._cited ? '<span class="ev-unused">not cited</span>' : ""}</div>
      <div class="ev-pub">${esc(e.publisher)} · ${esc(e.year)}</div>
      <div class="ev-loc"><strong>${esc(e.label)}</strong>${e.section ? ` <span class="sec">· ${esc(e.section)}</span>` : ""}${provs}</div>
      <div class="ev-excerpt">${markdown(e.excerpt)}</div>
      <div class="ev-actions">
        <button type="button" data-unit="${esc(e.unit_id)}">Show the full ${e.unit_id.includes(":slide:") ? "slide" : e.unit_id.includes(":page:") ? "page" : "question"}</button>
        <a href="${esc(e.open_url)}" target="_blank" rel="noopener">Open the original file ↗</a>
      </div>
    </article>`;
  }).join("");
}

function flashEvidence(bot, n) {
  renderEvidence(bot);
  const card = document.getElementById(`ev-${bot.dataset.id}-${n}`);
  if (card) {
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    card.classList.add("flash");
    setTimeout(() => card.classList.remove("flash"), 1600);
  }
}

async function showUnit(id) {
  const body = $("#unitBody");
  body.innerHTML = '<div class="status"><span class="spinner"></span> Loading…</div>';
  $("#unitDialog").showModal();
  const r = await fetch(`/api/unit/${encodeURIComponent(id).replace(/%3A/g, ":")}`);
  if (!r.ok) { body.innerHTML = '<p class="error-box">Could not load this part of the file.</p>'; return; }
  const u = await r.json();
  const charts = (u.charts || []).map((c) => `
    <div class="chart-block"><h4>${esc(c.title || "Chart")} <span class="prov ${c.provenance}">${esc(PROV[c.provenance][0])}</span></h4>
      ${c.provenance === "vision" ? `<p class="meta">Read from the image by ${esc(c.model)}${c.numbers_total ? ` · ${c.numbers_in_text} of ${c.numbers_total} numbers also appear in the page's text` : ""}. Check against the original.</p>` : ""}
      <div class="answer">${markdown(c.markdown)}</div></div>`).join("");
  body.innerHTML = `
    <h2>${esc(u.label)}${u.title ? ` — ${esc(u.title)}` : ""}</h2>
    <div class="src-line">${esc(u.source_title)} · ${esc(u.publisher)}${u.section ? ` · section: ${esc(u.section)}` : ""} ·
      <a href="${esc(u.open_url || u.landing_url)}" target="_blank" rel="noopener">open the original ↗</a></div>
    ${u.has_thumb ? `<img class="thumb" src="/api/thumb/${esc(u.id)}" alt="Image of ${esc(u.label)}">` : ""}
    ${u.text ? `<pre>${esc(u.text)}</pre>` : ""}
    ${charts}`;
}

// ---------- chat ----------
function addUser(text) {
  $("#welcome")?.remove();
  const el = document.createElement("div");
  el.className = "msg-user";
  el.textContent = text;
  messagesEl.appendChild(el);
}

let botCounter = 0;
function addBot() {
  const el = document.createElement("div");
  el.className = "msg-bot";
  el.dataset.id = String(++botCounter);
  el.innerHTML = '<div class="route" hidden></div><div class="status"><span class="spinner"></span><span class="status-text">Thinking…</span></div><div class="answer"></div><div class="extra"></div>';
  messagesEl.appendChild(el);
  el.addEventListener("click", (ev) => {
    const c = ev.target.closest(".cite");
    if (c) { flashEvidence(el, Number(c.dataset.n)); return; }
    if (el._evidence) renderEvidence(el);
  });
  return el;
}

function checkHtml(check) {
  if (!check) return "";
  const bad = check.unsupported || [];
  const loose = check.uncited_statements || [];
  let html = "";
  if (check.numbers && !bad.length) {
    html += `<div class="check ok">✓ All ${check.numbers} figure${check.numbers === 1 ? "" : "s"} in this answer appear in the cited sources.</div>`;
  } else if (bad.length) {
    const list = bad.map((b) => `<li><strong>${esc(b.number)}</strong> — “${esc(b.sentence)}”</li>`).join("");
    html += `<div class="check warn"><details><summary>⚠ ${bad.length} of ${check.numbers} figures could not be found in the cited sources (they may be calculated or wrong). Check before using.</summary><ul>${list}</ul></details></div>`;
  }
  if (loose.length) {
    const list = loose.map((s) => `<li>“${esc(s)}”</li>`).join("");
    html += `<div class="check warn"><details><summary>⚠ ${loose.length} statement${loose.length === 1 ? " has" : "s have"} no citation, so ${loose.length === 1 ? "it" : "they"} may not come from the files.</summary><ul>${list}</ul></details></div>`;
  }
  return html;
}

async function ask(question) {
  if (busy || !question.trim()) return;
  busy = true; askBtn.disabled = true;
  addUser(question);
  const bot = addBot();
  const statusEl = bot.querySelector(".status");
  const statusText = bot.querySelector(".status-text");
  const answerEl = bot.querySelector(".answer");
  const extraEl = bot.querySelector(".extra");
  const routeEl = bot.querySelector(".route");
  let text = "";
  // keep the newest part of the answer in view (above the sticky question box)
  const follow = () => {
    if (bot.getBoundingClientRect().bottom > window.innerHeight - 110) bot.scrollIntoView({ block: "end" });
  };
  bot.scrollIntoView({ behavior: "smooth", block: "end" });

  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history: history.slice(-6) }),
    });
    if (!r.ok) {
      const d = await r.json().catch(() => ({}));
      throw new Error(d.detail || `Request failed (${r.status})`);
    }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
        if (!chunk.startsWith("data:")) continue;
        const ev = JSON.parse(chunk.slice(5));
        if (ev.type === "status") statusText.textContent = ev.text + "…";
        else if (ev.type === "route") {
          if (ev.sources.length) {
            routeEl.hidden = false;
            routeEl.innerHTML = "Looked first in: " + ev.sources.map((s) => `<span class="chip">${esc(s.name)}</span>`).join("");
          }
        } else if (ev.type === "sources") {
          bot._evidence = ev.items;
          renderEvidence(bot);
        } else if (ev.type === "token") {
          statusEl.hidden = true;
          text += ev.text;
          answerEl.innerHTML = markdown(text);
          follow();
        } else if (ev.type === "not_found") {
          statusEl.hidden = true;
          bot._notFound = true;
          answerEl.innerHTML = `<div class="notfound"><strong>Not in the files</strong>${esc(ev.text)}</div>`;
          text = ev.text;
          if (bot._evidence) renderEvidence(bot);
          follow();
        } else if (ev.type === "done") {
          statusEl.hidden = true;
          bot._cited = ev.cited || [];
          if (ev.kind === "small_talk") {
            bot._evidence = [];  // nothing was looked up
            renderEvidence(bot);
            follow();
            continue;
          }
          if (ev.answerable) extraEl.innerHTML = checkHtml(ev.check);
          const t = ev.timing || {};
          extraEl.innerHTML += `<div class="meta">${esc(ev.model || "")} · ${t.total_s ?? "?"}s</div>`;
          if (bot._evidence) renderEvidence(bot);
          follow();
        } else if (ev.type === "error") {
          throw new Error(ev.text);
        }
      }
    }
    history.push({ role: "user", content: question }, { role: "assistant", content: text.slice(0, 1500) });
  } catch (e) {
    statusEl.hidden = true;
    answerEl.innerHTML = `<div class="error-box">${esc(e.message || "Something went wrong.")}</div>`;
  } finally {
    busy = false; askBtn.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = input.value.trim();
  input.value = "";
  input.style.height = "auto";
  ask(q);
});
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});
input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 160) + "px"; });
document.addEventListener("click", (e) => {
  const ex = e.target.closest(".example");
  if (ex) ask(ex.textContent.trim());
  const u = e.target.closest("[data-unit]");
  if (u) showUnit(u.dataset.unit);
});
$("#sourcesBtn").addEventListener("click", showSources);
pollStatus();
