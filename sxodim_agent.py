# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Sxodim Agent — «Куда сходить в Алматы»
#
# Пайплайн: парсинг `sxodim.com/almaty` (Jina Reader) → структурирование в JSON
# (gpt-5-mini) → агент-рекомендатель (gpt-5-mini) → **бонус:** ORPO-дообучение
# Llama-3.1-8B на «дружелюбный» стиль + сравнение моделей «лицом к лицу».
#
# **Как запускать на Google Colab (GPU T4):**
# 1. Загрузите этот файл `sxodim_agent.py` в сессию Colab.
# 2. Задайте секреты в Colab Secrets (или локальный `.env`): `OPENAI_API_KEY`, `HF_TOKEN`.
# 3. `pip install jupytext` → `jupytext --to notebook sxodim_agent.py`.
# 4. Откройте `sxodim_agent.ipynb` → **Runtime → Run all**.
# 5. Сохраните ноутбук вместе с выводами ячеек.
#
# Код повторяет стиль изученного шаблона (Unsloth + TRL `ORPOTrainer`). Каждое
# отклонение от шаблона помечено комментарием `# CHANGED:` / `# ADDED:`.

# %%
# ============================================================
# 1. INSTALL DEPENDENCIES
# Purpose: общие библиотеки + закреплённый стек Unsloth/TRL (ORPO).
# ============================================================
# CHANGED: устанавливаем через subprocess (а не `!pip`), чтобы файл проходил
# локальную проверку `python -m py_compile`. На Colab выполняется как обычно.
import subprocess


def _sh(cmd: str):
    print(">>", cmd)
    subprocess.run(cmd, shell=True, check=True)


INSTALL_DEPS = True  # поставьте False при повторном запуске, если всё уже стоит.
if INSTALL_DEPS:
    _sh("pip install --upgrade -qqq uv")
    # Общие зависимости (data-prep, парсинг, метрики, графики).
    _sh("uv pip install -q --system "
        "openai datasets huggingface_hub accelerate pandas tqdm matplotlib "
        "python-dotenv requests")
    # ADDED: закреплённый стек Unsloth (как в шаблоне). Порядок важен.
    _sh("uv pip install -q --system "
        "'torch>=2.8.0' 'triton>=3.4.0' torchvision bitsandbytes==0.48.0 "
        "transformers==4.56.2")
    _sh("uv pip install -q --system "
        "'unsloth_zoo[base] @ git+https://github.com/unslothai/unsloth-zoo' "
        "'unsloth[base] @ git+https://github.com/unslothai/unsloth'")
    _sh("uv pip install -q --system --no-deps trl==0.22.2")
print("Install cell done.")

# %%
# ============================================================
# 2. IMPORTS + ENVIRONMENT CHECK
# ============================================================
import os
import gc
import re
import json
import time
import random
import hashlib
import calendar
from pathlib import Path
from datetime import date

import requests
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
from openai import OpenAI
from datasets import Dataset
from huggingface_hub import login

# ADDED: ORPO вместо SFT — берём тренер предпочтений из TRL.
from trl import ORPOConfig, ORPOTrainer

# Unsloth — быстрый загрузчик/тренер для 4-bit на T4.
from unsloth import FastLanguageModel

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")

# %%
# ============================================================
# 3. PROJECT CONFIGURATION
# ============================================================
CONFIG = {
    # ---- Hugging Face ----
    "hf_username": "timkaiyr",
    "dataset_name": "sxodim-friendly-orpo",
    "model_name": "sxodim-friendly-guide-llama3.1-8b",

    # ---- Модели ----
    # CHANGED: базовая модель — Llama-3.1-8B Instruct (Unsloth 4-bit).
    "base_model_unsloth": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    # gpt-5-mini: структурирование данных, основной агент, генерация пар, судья.
    "openai_model": "gpt-5-mini",

    # ---- Парсинг (Jina Reader, «Rich ~80») ----
    "jina_prefix": "https://r.jina.ai/",
    "cache_dir": "raw",         # кэш скачанных страниц (по URL) — переживает рестарт
    "sleep_sec": 0.7,           # пауза между запросами к Jina
    "max_events": 80,           # предел уникальных событий
    "raw_md_path": "sxodim_raw.md",
    "data_path": "sxodim_data.json",

    # ---- Датасет предпочтений (ORPO) ----
    "num_pref_examples": 300,
    "pref_batch": 5,            # сколько примеров за один вызов gpt-5-mini
    "pref_events_per_prompt": 4,
    "orpo_dataset_path": "sxodim_orpo_dataset.json",

    # ---- Обучение (ORPO) ----
    "num_epochs": 3,
    "batch_size": 2,
    "gradient_accumulation": 4,
    "learning_rate": 5e-6,      # ORPO обычно меньше, чем SFT
    "beta": 0.1,                # сила предпочтения chosen над rejected
    "max_length": 1024,
    "max_prompt_length": 640,

    # ---- LoRA ----
    "lora_r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0,

    # ---- Выходные файлы ----
    "output_dir": "orpo_output",
    "local_model_dir": "sxodim_friendly_lora",
    "loss_curve_path": "loss_curve.png",
    "comparison_csv": "model_comparison.csv",
    "examples_md": "agent_examples.md",
}

DATASET_REPO = f"{CONFIG['hf_username']}/{CONFIG['dataset_name']}"
MODEL_REPO = f"{CONFIG['hf_username']}/{CONFIG['model_name']}"

# Автовыбор точности (T4 не поддерживает bf16 → fp16).
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
USE_FP16 = torch.cuda.is_available() and not USE_BF16
print(f"Dataset repo: {DATASET_REPO}")
print(f"Model repo:   {MODEL_REPO}")
print(f"USE_BF16: {USE_BF16} | USE_FP16: {USE_FP16}")

# 6 вопросов из ТЗ — используются для агента и для сравнения моделей.
TEST_QUESTIONS = [
    "Куда сходить на выходных?",
    "Что нового открылось в Алматы?",
    "Посоветуй место для свидания",
    "Куда сводить ребёнка?",
    "Какие концерты будут?",
    "Где вкусно поесть?",
]

# %%
# ============================================================
# 4. LOGINS (OpenAI + Hugging Face)
# Purpose: читаем ключи из Colab Secrets (userdata) c запасным вариантом .env.
# ============================================================
def _load_secret(name: str):
    # 1) Colab Secrets
    try:
        from google.colab import userdata  # type: ignore
        val = userdata.get(name)
        if val:
            return val
    except Exception:
        pass
    # 2) переменная окружения / .env
    if os.environ.get(name):
        return os.environ[name]
    try:
        from dotenv import load_dotenv
        load_dotenv()
        return os.environ.get(name)
    except Exception:
        return None


for _key in ("OPENAI_API_KEY", "HF_TOKEN"):
    _val = _load_secret(_key)
    if _val:
        os.environ[_key] = _val

if os.environ.get("HF_TOKEN"):
    login(os.environ["HF_TOKEN"])
    print("HF: logged in.")
else:
    print("HF: HF_TOKEN не найден (пуш на Hub будет пропущен).")

client = OpenAI()  # берёт OPENAI_API_KEY из окружения
print("OpenAI client ready.")

# %%
# ============================================================
# 5. SCRAPE sxodim.com/almaty (ADDED — Jina Reader, «Rich ~80»)
# Purpose: собрать ссылки событий из лент по времени/тематике, затем скачать
#          страницы событий. Всё через Jina Reader → markdown, с кэшем и паузами.
# ============================================================
CACHE_DIR = Path(CONFIG["cache_dir"])
CACHE_DIR.mkdir(exist_ok=True)


def fetch_markdown(url: str, retries: int = 1) -> str:
    """GET https://r.jina.ai/<url> → markdown. Кэшируем по URL, спим, ретраим."""
    cache_fp = CACHE_DIR / (hashlib.md5(url.encode()).hexdigest() + ".md")
    if cache_fp.exists():
        return cache_fp.read_text(encoding="utf-8")
    for attempt in range(retries + 1):
        try:
            resp = requests.get(CONFIG["jina_prefix"] + url, timeout=60)
            if resp.status_code == 200 and len(resp.text) > 200:
                cache_fp.write_text(resp.text, encoding="utf-8")
                time.sleep(CONFIG["sleep_sec"])
                return resp.text
            print(f"  status {resp.status_code} for {url}")
        except Exception as exc:
            print(f"  fetch error: {exc}")
        time.sleep(2 * (attempt + 1))  # backoff
    print(f"  !! failed: {url}")
    return ""


# Ленты по ВРЕМЕНИ → тег timeframe. «Месяц» — это диапазон дат (строим на лету).
_today = date.today()
_last_day = calendar.monthrange(_today.year, _today.month)[1]
_month_url = (f"https://sxodim.com/almaty/search-events"
              f"?date_from=01.{_today.month:02d}.{_today.year}"
              f"&date_to={_last_day}.{_today.month:02d}.{_today.year}")
TIMING_FEEDS = {
    "today": "https://sxodim.com/almaty/events/today",
    "week": "https://sxodim.com/almaty/events/week",
    "weekend": "https://sxodim.com/almaty/events/weekend",
    "month": _month_url,
}
# Тематические ленты → тег category.
CATEGORY_FEEDS = {
    "concert": "https://sxodim.com/almaty/events/kontserty",
    "theatre": "https://sxodim.com/almaty/events/teatr",
    "kids": "https://sxodim.com/almaty/events/kids",
    "exhibition": "https://sxodim.com/almaty/events/vystavki",
    "food": "https://sxodim.com/almaty/events/vkuskino",
    "entertainment": "https://sxodim.com/almaty/events/razvlecheniya",
    "sport": "https://sxodim.com/almaty/events/sport",
    "festival": "https://sxodim.com/almaty/events/festivali",
    "standup": "https://sxodim.com/almaty/events/standup",
    "cinema": "https://sxodim.com/almaty/events/screening",
}

_EVENT_RE = re.compile(r"https://sxodim\.com/almaty/event/[a-z0-9\-]+", re.IGNORECASE)


def _event_urls(md: str):
    seen = []
    for u in _EVENT_RE.findall(md):
        u = u.rstrip("/")
        if u not in seen:
            seen.append(u)
    return seen


# --- Проход 1: собрать ссылки событий + теги timeframe/category ---
events = {}         # url -> {"url", "timeframes": set, "categories": set}
raw_parts = []
for _tf, _url in TIMING_FEEDS.items():
    md = fetch_markdown(_url)
    raw_parts.append(f"\n\n===== TIMING FEED: {_tf} =====\n" + md[:1500])
    found = _event_urls(md)
    for eu in found:
        events.setdefault(eu, {"url": eu, "timeframes": set(), "categories": set()})["timeframes"].add(_tf)
    print(f"timing '{_tf}': {len(found)} events (всего {len(events)})")

for _cat, _url in CATEGORY_FEEDS.items():
    md = fetch_markdown(_url)
    found = _event_urls(md)
    for eu in found:
        events.setdefault(eu, {"url": eu, "timeframes": set(), "categories": set()})["categories"].add(_cat)
    print(f"category '{_cat}': {len(found)} events (всего {len(events)})")

event_list = list(events.values())[:CONFIG["max_events"]]
Path(CONFIG["raw_md_path"]).write_text("".join(raw_parts), encoding="utf-8")
print(f"\nВсего уникальных событий: {len(events)} | берём: {len(event_list)}")
print("---- фрагмент распарсенных данных (sxodim_raw.md) ----")
print("".join(raw_parts)[:800])

# %%
# ============================================================
# 6. STRUCTURE → JSON (gpt-5-mini)
# Purpose: по markdown страницы каждого события извлечь чистые поля.
#          Комбинированную строку («от 8000 тенге, 18 июля 19:30, ул. ...»)
#          парсит модель, т.к. в ней есть внутренние запятые.
# ============================================================
STRUCTURE_PROMPT = """Ты — аккуратный парсер афиши. Ниже markdown страницы ОДНОГО \
события с сайта sxodim.com. Извлеки данные ГЛАВНОГО события (заголовок вверху \
страницы), игнорируя меню, рекламу, похожие события, теги и комментарии.

Верни СТРОГО JSON:
{{"title": "...", "date": "...", "time": "...", "location": "...", "price": "...", "description": "..."}}

Правила:
- Если поля нет — пустая строка "".
- "price" — как на сайте (например "от 8000 тенге" или "бесплатно").
- "location" — площадка и адрес.
- "description" — 1–2 предложения по сути события на русском.

MARKDOWN:
\"\"\"{md}\"\"\""""


def gpt_json(prompt: str, max_tokens: int = 900):
    """Вызов gpt-5-mini со строгим JSON. Без кастомной температуры; защитный парс."""
    try:
        resp = client.chat.completions.create(
            model=CONFIG["openai_model"],
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            max_completion_tokens=max_tokens,
        )
        return json.loads(resp.choices[0].message.content)
    except Exception as exc:
        print(f"  gpt_json error: {exc}")
        return None


def _clean_detail(md: str) -> str:
    if "Markdown Content:" in md:
        md = md.split("Markdown Content:", 1)[1]
    for cut in ("### Комментарии", "Дата публикации:", "Я пойду!", "Отметьтесь и расскажите"):
        if cut in md:
            md = md.split(cut, 1)[0]
    return md.strip()[:4000]


# --- Проход 2: скачать страницы событий и структурировать ---
DATA = []
_seen_titles = set()
for e in tqdm(event_list, desc="structuring"):
    detail = _clean_detail(fetch_markdown(e["url"]))
    if not detail:
        continue
    obj = gpt_json(STRUCTURE_PROMPT.format(md=detail))
    if not obj or not obj.get("title"):
        continue
    title = obj["title"].strip()
    if title.lower() in _seen_titles:
        continue
    _seen_titles.add(title.lower())
    date_str = obj.get("date", "").strip()
    if obj.get("time", "").strip():
        date_str = (date_str + " " + obj["time"].strip()).strip()
    DATA.append({
        "title": title,
        "category": ", ".join(sorted(e["categories"])) or "событие",
        "timeframe": ", ".join(sorted(e["timeframes"])),
        "date": date_str,
        "location": obj.get("location", "").strip(),
        "price": obj.get("price", "").strip(),
        "description": obj.get("description", "").strip(),
        "url": e["url"],
    })

with open(CONFIG["data_path"], "w", encoding="utf-8") as f:
    json.dump(DATA, f, ensure_ascii=False, indent=2)
print(f"\nСтруктурировано событий: {len(DATA)} → {CONFIG['data_path']}")
print("---- пример структурированного события ----")
print(json.dumps(DATA[0], ensure_ascii=False, indent=2) if DATA else "нет данных")

# %%
# ============================================================
# 7. AGENT (gpt-5-mini) + общий retrieval
# Purpose: по вопросу отобрать релевантные события (фильтр по timeframe/category)
#          и одинаково подать их обеим моделям (gpt-5-mini и Llama).
# ============================================================
def format_event(e: dict) -> str:
    parts = [e["title"]]
    if e["date"]:
        parts.append(e["date"])
    if e["location"]:
        parts.append(e["location"])
    if e["price"]:
        parts.append(e["price"])
    line = "- " + " | ".join(parts)
    if e["description"]:
        line += f"\n  {e['description']}"
    return line


# Простое сопоставление «ключевое слово вопроса → фильтр» («минимум магии»).
_TF_HINTS = [("выходн", "weekend"), ("сегодня", "today"), ("недел", "week"), ("месяц", "month")]
_CAT_HINTS = [("концерт", "concert"), ("театр", "theatre"), ("спектакл", "theatre"),
              ("ребен", "kids"), ("ребён", "kids"), ("дет", "kids"), ("выставк", "exhibition"),
              ("поесть", "food"), ("еда", "food"), ("ресторан", "food"), ("покушать", "food"),
              ("спорт", "sport"), ("фестивал", "festival"), ("стендап", "standup"),
              ("кино", "cinema"), ("фильм", "cinema")]


def retrieve_events(question: str, data=None, k: int = 8):
    data = DATA if data is None else data
    q = question.lower()
    scored = []
    for e in data:
        score = 0
        hay = f"{e['category']} {e['timeframe']} {e['title']} {e['description']}".lower()
        for kw, tf in _TF_HINTS:
            if kw in q and tf in e["timeframe"]:
                score += 3
        for kw, cat in _CAT_HINTS:
            if kw in q and cat in e["category"]:
                score += 3
        for tok in re.findall(r"\w{4,}", q):
            if tok in hay:
                score += 1
        scored.append((score, e))
    scored.sort(key=lambda x: -x[0])
    top = [e for s, e in scored if s > 0][:k]
    return top or data[:k]


AGENT_SYSTEM = (
    "Ты — гид по Алматы «Куда сходить». По вопросу пользователя порекомендуй, "
    "куда пойти, опираясь ТОЛЬКО на список событий ниже. Будь полезным и "
    "конкретным: называй события, даты, места и цены. Не выдумывай события."
)


def build_user_msg(question: str, evs) -> str:
    ctx = "\n".join(format_event(e) for e in evs)
    return f"Вопрос: {question}\n\nАктуальные события:\n{ctx}"


def ask_gpt_agent(question: str) -> str:
    evs = retrieve_events(question)
    resp = client.chat.completions.create(
        model=CONFIG["openai_model"],
        messages=[
            {"role": "system", "content": AGENT_SYSTEM},
            {"role": "user", "content": build_user_msg(question, evs)},
        ],
        max_completion_tokens=600,
    )
    return resp.choices[0].message.content.strip()


print("==== Ответы агента gpt-5-mini на 6 вопросов из ТЗ ====\n")
for _q in TEST_QUESTIONS:
    print(f"❓ {_q}")
    print(ask_gpt_agent(_q))
    print("-" * 60)

# %%
# ============================================================
# 8. BUILD ORPO PREFERENCE DATASET (gpt-5-mini) [BONUS]
# Purpose: для «куда сходить» вопросов генерируем пары:
#          chosen = дружелюбный ответ, rejected = сухой. С контекстом событий,
#          чтобы обучение совпадало с инференсом (grounded).
# ============================================================
PREF_PROMPT = """Ты помогаешь собрать данные для обучения дружелюбного гида по Алматы.

Вот несколько реальных событий:
{events}

Придумай {n} РАЗНЫХ реалистичных вопросов пользователя в стиле «куда сходить»
(на выходных, свидание, с ребёнком, концерт, поесть, что нового и т.п.).
Для каждого вопроса напиши два ответа, опираясь на события выше:
- "friendly_answer": тёплый, живой, с эмодзи и восклицаниями, на «ты», с
  конкретными событиями и небольшим личным советом, в конце — вопрос-приглашение.
- "dry_answer": сухой, формальный, безэмоциональный список без эмодзи.

Верни СТРОГО JSON: {{"examples": [{{"question": "...", "friendly_answer": "...", "dry_answer": "..."}}]}}"""

random.seed(42)
orpo_rows = []
pref_preview = []
_pbar = tqdm(total=CONFIG["num_pref_examples"], desc="pref pairs")
while len(orpo_rows) < CONFIG["num_pref_examples"]:
    sample = random.sample(DATA, min(CONFIG["pref_events_per_prompt"], len(DATA)))
    ctx = "\n".join(format_event(e) for e in sample)
    obj = gpt_json(PREF_PROMPT.format(events=ctx, n=CONFIG["pref_batch"]), max_tokens=2200)
    if not obj:
        continue
    for ex in obj.get("examples", []):
        q, fa, da = ex.get("question"), ex.get("friendly_answer"), ex.get("dry_answer")
        if not (q and fa and da):
            continue
        user = build_user_msg(q, sample)
        orpo_rows.append({
            "prompt": [{"role": "system", "content": AGENT_SYSTEM},
                       {"role": "user", "content": user}],
            "chosen": [{"role": "assistant", "content": fa.strip()}],
            "rejected": [{"role": "assistant", "content": da.strip()}],
        })
        pref_preview.append({"question": q, "friendly": fa.strip(), "dry": da.strip()})
        _pbar.update(1)
        if len(orpo_rows) >= CONFIG["num_pref_examples"]:
            break
_pbar.close()

with open(CONFIG["orpo_dataset_path"], "w", encoding="utf-8") as f:
    json.dump(orpo_rows, f, ensure_ascii=False, indent=2)
print(f"\nORPO примеров: {len(orpo_rows)} → {CONFIG['orpo_dataset_path']}")
print("---- пример пары (friendly vs dry) ----")
print(json.dumps(pref_preview[0], ensure_ascii=False, indent=2))

# HF Dataset + split
orpo_dataset = Dataset.from_list(orpo_rows)
orpo_split = orpo_dataset.train_test_split(test_size=0.1, seed=42)
orpo_train_dataset = orpo_split["train"]
orpo_eval_dataset = orpo_split["test"]
print(f"train: {len(orpo_train_dataset)} | eval: {len(orpo_eval_dataset)}")

# %%
# ============================================================
# 9. LOAD MODEL (Unsloth, 4-bit)
# ============================================================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=CONFIG["base_model_unsloth"],
    max_seq_length=CONFIG["max_length"],
    load_in_4bit=True,
)
print(f"Loaded: {CONFIG['base_model_unsloth']}")

# %%
# ============================================================
# 10. APPLY LORA (Unsloth)
# ============================================================
model = FastLanguageModel.get_peft_model(
    model,
    r=CONFIG["lora_r"],
    lora_alpha=CONFIG["lora_alpha"],
    lora_dropout=CONFIG["lora_dropout"],
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    bias="none",
    use_gradient_checkpointing="unsloth",
)
_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
_total = sum(p.numel() for p in model.parameters())
print(f"Trainable: {_trainable:,} / {_total:,} ({100 * _trainable / _total:.2f}%)")

# %%
# ============================================================
# 11. ORPO TRAINING CONFIG  (mirrors template §21B — Unsloth ORPO)
# ============================================================
orpo_args = ORPOConfig(
    output_dir=CONFIG["output_dir"],
    beta=CONFIG["beta"],
    per_device_train_batch_size=CONFIG["batch_size"],
    per_device_eval_batch_size=CONFIG["batch_size"],
    gradient_accumulation_steps=CONFIG["gradient_accumulation"],
    num_train_epochs=CONFIG["num_epochs"],
    learning_rate=CONFIG["learning_rate"],
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    optim="adamw_8bit",              # низкий VRAM на T4
    weight_decay=0.01,
    max_length=CONFIG["max_length"],
    max_prompt_length=CONFIG["max_prompt_length"],
    logging_steps=10,
    report_to="none",
    eval_strategy="steps",
    eval_steps=25,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
    bf16=USE_BF16,
    fp16=USE_FP16,
    gradient_checkpointing=False,    # Unsloth уже включил его в get_peft_model
    seed=42,
)
print("ORPO config ready.")

# %%
# ============================================================
# 12. CREATE ORPO TRAINER  (mirrors template §22)
# ============================================================
# NOTE: trl==0.22.2 принимает tokenizer=. Если версия ругается — заменить на
# processing_class=tokenizer.  # CHANGED (по необходимости)
orpo_trainer = ORPOTrainer(
    model=model,
    args=orpo_args,
    train_dataset=orpo_train_dataset,
    eval_dataset=orpo_eval_dataset,
    tokenizer=tokenizer,
)
print("ORPOTrainer ready.")

# %%
# ============================================================
# 13. TRAIN + LOSS CURVE (ADDED — matplotlib)
# ============================================================
train_result = orpo_trainer.train()
print(f"Training loss: {train_result.training_loss:.4f}")

_hist = orpo_trainer.state.log_history
_tr = [(h["step"], h["loss"]) for h in _hist if "loss" in h]
_ev = [(h["step"], h["eval_loss"]) for h in _hist if "eval_loss" in h]
plt.figure(figsize=(7, 4))
if _tr:
    plt.plot(*zip(*_tr), label="train loss")
if _ev:
    plt.plot(*zip(*_ev), marker="o", label="eval loss")
plt.xlabel("step")
plt.ylabel("loss")
plt.title("ORPO training — Sxodim friendly guide")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(CONFIG["loss_curve_path"], dpi=120, bbox_inches="tight")
plt.show()
print(f"Saved: {CONFIG['loss_curve_path']}")

# %%
# ============================================================
# 14. SAVE MODEL (LoRA-адаптер)
# ============================================================
orpo_trainer.save_model(CONFIG["local_model_dir"])
tokenizer.save_pretrained(CONFIG["local_model_dir"])
print(f"Saved LoRA adapter → {CONFIG['local_model_dir']}")
# Опционально: пуш на Hub (раскомментируйте при наличии HF_TOKEN)
# model.push_to_hub(MODEL_REPO); tokenizer.push_to_hub(MODEL_REPO)

# %%
# ============================================================
# 15. HEAD-TO-HEAD COMPARISON — gpt-5-mini vs base-Llama vs ORPO-Llama [BONUS]
# Purpose: на одних и тех же вопросах и событиях сравнить три ответа.
#          base-Llama получаем через model.disable_adapter() — без второй 8B.
# ============================================================
FastLanguageModel.for_inference(model)

_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿←-⇿⬀-⯿]")


def friendliness(text: str) -> int:
    """Простая эвристика «дружелюбности»: эмодзи, восклицания, тёплые слова."""
    warm = sum(w in text.lower() for w in
               ["привет", "рекоменд", "советую", "обязательно", "классн",
                "отличн", "здорово", "любим", "тебе", "тебя"])
    return text.count("!") + 2 * len(_EMOJI_RE.findall(text)) + warm


def ask_llama(question: str, use_adapter: bool = True, max_new_tokens: int = 400) -> str:
    evs = retrieve_events(question)
    msgs = [{"role": "system", "content": AGENT_SYSTEM},
            {"role": "user", "content": build_user_msg(question, evs)}]
    inputs = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)

    def _gen():
        with torch.no_grad():
            out = model.generate(
                input_ids=inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True).strip()

    if use_adapter:
        return _gen()
    with model.disable_adapter():   # поведение БАЗОВОЙ модели без второй загрузки
        return _gen()


JUDGE_PROMPT = """Вопрос пользователя: "{q}"

Три ответа гида по Алматы:
A (gpt-5-mini): {a}
B (базовая Llama): {b}
C (ORPO-Llama): {c}

Оцени. Верни СТРОГО JSON:
{{"friendliest": "A|B|C", "best_overall": "A|B|C", "comment": "1 короткое предложение"}}"""

comparison = []
for _q in TEST_QUESTIONS:
    a = ask_gpt_agent(_q)
    b = ask_llama(_q, use_adapter=False)   # base
    c = ask_llama(_q, use_adapter=True)    # ORPO
    verdict = gpt_json(JUDGE_PROMPT.format(q=_q, a=a, b=b, c=c), max_tokens=300) or {}
    comparison.append({
        "question": _q,
        "gpt5mini": a, "base_llama": b, "orpo_llama": c,
        "friend_gpt": friendliness(a),
        "friend_base": friendliness(b),
        "friend_orpo": friendliness(c),
        "friendliest": verdict.get("friendliest", ""),
        "best_overall": verdict.get("best_overall", ""),
        "judge_comment": verdict.get("comment", ""),
    })
    print(f"\n❓ {_q}")
    print(f"  friendliness  gpt5mini={friendliness(a)}  base={friendliness(b)}  orpo={friendliness(c)}")
    print(f"  судья: friendliest={verdict.get('friendliest','')}  best={verdict.get('best_overall','')}")

comp_df = pd.DataFrame(comparison)
comp_df.to_csv(CONFIG["comparison_csv"], index=False)
print(f"\nСредняя дружелюбность → gpt5mini={comp_df.friend_gpt.mean():.1f}  "
      f"base={comp_df.friend_base.mean():.1f}  orpo={comp_df.friend_orpo.mean():.1f}")
print(f"Saved: {CONFIG['comparison_csv']}")
print(comp_df[["question", "friend_base", "friend_orpo", "friendliest", "best_overall"]].to_string(index=False))

# %%
# ============================================================
# 16. WRITE agent_examples.md (5+ диалогов, обе модели рядом)
# ============================================================
_lines = ["# Примеры диалогов с агентом «Куда сходить в Алматы»\n",
          "Для каждого вопроса — ответ основного агента (gpt-5-mini) и "
          "ORPO-дообученной Llama, плюс вердикт судьи.\n"]
for _i, row in enumerate(comparison, 1):
    _lines.append(f"\n## {_i}. {row['question']}\n")
    _lines.append(f"**🤖 gpt-5-mini агент:**\n\n{row['gpt5mini']}\n")
    _lines.append(f"**🦙 ORPO-Llama агент:**\n\n{row['orpo_llama']}\n")
    _lines.append(f"*Дружелюбность: base={row['friend_base']} → orpo={row['friend_orpo']}. "
                  f"Судья: самый тёплый — {row['friendliest']}, лучший — {row['best_overall']}.*\n")
    _lines.append("\n---\n")
Path(CONFIG["examples_md"]).write_text("".join(_lines), encoding="utf-8")
print(f"Saved: {CONFIG['examples_md']} ({len(comparison)} диалогов)")

# Финальная очистка VRAM.
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print("Done.")
