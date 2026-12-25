import logging
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from qdrant_client import QdrantClient

from common import load_catalog
from extract import extract_fields, extract_requirements
from answer import (
    make_template_answer,
    missing_parameters,
    find_problems,
    description_part,
    short_text,
)
from src.encoder_onnx import Searcher as ONNXSearcher
from webapp.db import COLLECTION, make_client, ensure_database, search_database
from webapp.schemas import PredictRequest, PredictResponse, ProductOut
import os
import httpx

LLM_URL = os.getenv("LLM_URL", "http://llm:8001")

MODEL_VERSION = "rubert-tiny2-exp3_new_ep10-onnx"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("webapp")

app = FastAPI(title="Обработка клиентской заявки")

state = {}


@app.on_event("startup")
def startup():
    logger.info("Загрузка ONNX-энкодера...")
    searcher = ONNXSearcher(
        onnx_path="models/rubert_tiny2.onnx",
        providers=["CPUExecutionProvider"],
    )
    client = make_client()
    inserted = ensure_database(client, searcher)
    if inserted:
        logger.info("Qdrant пуст — залито векторов: %d", inserted)

    state["searcher"] = searcher
    state["client"] = client
    state["catalog"] = load_catalog()
    logger.info("Готово. Товаров: %d, фрагментов: %d",
                len(searcher.products), len(searcher.chunk_texts))


@app.get("/health")
def health():
    client: QdrantClient = state["client"]
    ok = client.collection_exists(COLLECTION)
    return {"status": "ok" if ok else "degraded",
            "model_version": MODEL_VERSION,
            "qdrant": ok}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    started = time.perf_counter()
    searcher = state["searcher"]
    client = state["client"]
    catalog = state["catalog"]

    fields = extract_fields(req.letter)
    requirements = extract_requirements(req.letter)

    if req.model == "bm25":
        from bm25 import Searcher as BM25Searcher
        bm25 = BM25Searcher(catalog)
        ranked_ids = bm25.rank_ids([req.letter])[0][:3]
        top = []
        for pid in ranked_ids:
            p = next((x for x in catalog if x["id"] == pid), None)
            if p is None:
                continue
            text = (p["name"] + ". " + p["category"] + ". Назначения: "
                    + ", ".join(p["purposes"]) + ". " + p["application"])
            top.append({"id": p["id"], "name": p["name"], "score": None, "text": text})
        model_version = "bm25-stemming"
    else:
        vector = searcher.embed_texts([req.letter])[0].tolist()
        top = search_database(client, vector, top=3)
        model_version = MODEL_VERSION

    reasons = None
    if getattr(req, "use_llm", False):
        from answer import SYSTEM_PROMPT, build_user_prompt, parse_reasons
        user_prompt = build_user_prompt(req.letter, top)
        try:
            with httpx.Client(timeout=60) as hc:
                r = hc.post(
                    LLM_URL + "/generate",
                    json={"system_prompt": SYSTEM_PROMPT, "user_prompt": user_prompt},
                )
                r.raise_for_status()
                llm_text = r.json()["text"]
            reasons = parse_reasons(llm_text, len(top))
        except Exception as e:
            logger.warning("LLM error: %s", e)
            reasons = None

    answer_text = make_template_answer(fields, top, reasons)
    problems = find_problems(answer_text, req.letter, top, catalog)

    elapsed_ms = (time.perf_counter() - started) * 1000
    logger.info("predict: model=%s use_llm=%s len=%d ms=%.2f problems=%d",
                req.model, getattr(req, "use_llm", False),
                len(req.letter), elapsed_ms, len(problems))

    return PredictResponse(
        fields=fields,
        requirements=requirements,
        products=[
            ProductOut(
                id=p["id"],
                name=p["name"],
                score=round(p["score"], 4) if p.get("score") is not None else None,
                description=short_text(description_part(p["text"]), 300),
            )
            for p in top
        ],
        missing=missing_parameters(fields),
        answer=answer_text,
        problems=problems,
        model_version=model_version,
        inference_ms=round(elapsed_ms, 2),
    )


PAGE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Обработка клиентской заявки</title>
<style>
  :root { --blue:#1a56db; --bg:#f3f6fb; --line:#e3e8f0; --muted:#6b7280; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, Arial, sans-serif; background: var(--bg); color:#111827; }
  .top { background:#fff; border-bottom:1px solid var(--line); padding:12px 28px; display:flex; align-items:center; gap:24px; }
  .logo { font-weight:700; color:var(--blue); font-size:18px; }
  .top nav { display:flex; gap:18px; font-size:13px; color:#374151; }
  .wrap { max-width:1200px; margin:24px auto; padding:0 20px; }
  h1 { font-size:28px; margin:0 0 6px; }
  .sub { color:var(--muted); font-size:14px; margin-bottom:18px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:20px; }
  .card { background:#fff; border:1px solid var(--line); border-radius:12px; padding:18px; }
  .step { font-size:12px; letter-spacing:.08em; color:var(--muted); text-transform:uppercase; margin-bottom:6px; }
  h2 { font-size:18px; margin:0 0 12px; }
  textarea { width:100%; min-height:150px; padding:12px; border:1px solid var(--line); border-radius:8px; font-size:14px; resize:vertical; }
  .row { display:flex; justify-content:space-between; align-items:center; margin-top:8px; font-size:12px; color:var(--muted); }
  .models { display:flex; gap:14px; margin:12px 0; font-size:13px; }
  button { width:100%; background:var(--blue); color:#fff; border:0; border-radius:8px; padding:12px; font-size:15px; cursor:pointer; }
  button:disabled { opacity:.6; cursor:default; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  td { padding:8px 0; border-bottom:1px solid var(--line); vertical-align:top; }
  td:first-child { color:var(--muted); width:45%; }
  .err { color:#b91c1c; margin-top:10px; font-size:13px; }
  .products { margin-top:20px; display:grid; grid-template-columns:repeat(3, 1fr); gap:14px; }
  .product { background:#fff; border:1px solid var(--line); border-radius:10px; padding:14px; }
  .product b { display:block; margin-bottom:4px; }
  .meta { color:var(--muted); font-size:12px; margin-top:8px; }
  .answer { margin-top:20px; background:#fff; border:1px solid var(--line); border-radius:12px; padding:16px; white-space:pre-wrap; font-size:13px; }
</style>
</head>
<body>
<div class="top">
  <div class="logo">СТАРТ</div>
</div>
<div class="wrap">
  <h1>Обработка клиентской заявки</h1>
  <div class="sub">Введите запрос в свободной форме. Система выделит основные сведения и покажет варианты продукции из каталога.</div>

  <div class="grid">
    <div class="card">
      <div class="step">Шаг 01</div>
      <h2>Текст заявки</h2>
      <textarea id="letter">ООО Вектор ищет клей для склеивания резины с металлом. Требуется 200 кг, предпочтительная тара — металлические бочки. Поставка до 20.02.2027.</textarea>
      <div class="row"><span>Свободная форма</span><span id="len"></span></div>
      <div class="models">
        <label><input type="radio" name="model" value="onnx" checked> Обученный ONNX-энкодер</label>
        <label><input type="radio" name="model" value="bm25"> Baseline BM25</label>
        <label><input type="checkbox" id="use_llm"> Обоснования от LLM</label>
      </div>
      <button id="btn" onclick="send()">Обработать заявку →</button>
      <div class="err" id="err"></div>
    </div>

    <div class="card">
      <div class="step">Шаг 02</div>
      <h2>Извлечённые сведения</h2>
      <table id="fields"></table>
    </div>
  </div>

  <div class="products" id="products"></div>
  <div class="answer" id="answer" style="display:none"></div>
  <div class="meta" id="meta"></div>
</div>

<script>
const fieldLabels = {
  organization: "Наименование предприятия",
  quantity: "Количество продукции",
  materials: "Назначение / характеристики",
  packaging: "Предпочтительная тара",
  deadline: "Срок поставки",
  city: "Город доставки",
  contact: "Контактное лицо",
  phone: "Телефон"
};

function renderFields(fields, requirements, missing) {
  const rows = [];
  const add = (k, v) => rows.push(`<tr><td>${k}</td><td>${v || "Не указано"}</td></tr>`);
  add(fieldLabels.organization, fields.organization);
  add(fieldLabels.quantity, fields.quantity);
  add(fieldLabels.materials, (requirements.materials || []).join(", "));
  add(fieldLabels.packaging, fields.packaging);
  add(fieldLabels.deadline, fields.deadline);
  add(fieldLabels.city, fields.city);
  document.getElementById("fields").innerHTML = rows.join("");
}

async function send() {
  const letter = document.getElementById("letter").value;
  const model = document.querySelector('input[name="model"]:checked').value;
  const use_llm = document.getElementById("use_llm").checked;
  const err = document.getElementById("err");
  const btn = document.getElementById("btn");
  err.textContent = "";
  document.getElementById("products").innerHTML = "";
  document.getElementById("answer").style.display = "none";
  document.getElementById("meta").textContent = "";

  if (!letter.trim()) { err.textContent = "Письмо не должно быть пустым."; return; }
  btn.disabled = true;
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({letter, model, use_llm})
    });
    if (!res.ok) {
      const e = await res.json();
      err.textContent = "Ошибка: " + JSON.stringify(e.detail || e);
      return;
    }
    const d = await res.json();
    renderFields(d.fields, d.requirements, d.missing);
    const box = document.getElementById("products");
    box.innerHTML = d.products.map((p, i) =>
      `<div class="product"><b>${i+1}. ${p.name} (${p.id})</b>` +
      `<div class="meta">Близость: ${p.score ?? "—"}</div>` +
      `<div>${p.description}</div></div>`).join("");
    const ans = document.getElementById("answer");
    ans.style.display = "block";
    ans.textContent = d.answer;
    document.getElementById("meta").textContent =
      `Модель: ${d.model_version} · Время: ${d.inference_ms} мс` +
      (d.problems && d.problems.length ? ` · Замечания: ${d.problems.join("; ")}` : "");
  } catch (e) {
    err.textContent = "Ошибка сети: " + e.message;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE