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
# # Sxodim Agent — "Where to go in Almaty"
#
# Pipeline: scrape `sxodim.com/almaty` (Jina Reader) -> structure into JSON
# (gpt-5-mini) -> recommender agent (gpt-5-mini) -> **bonus:** ORPO fine-tuning of
# Llama-3.1-8B for a "friendly" style + a head-to-head model comparison.
#
# **How to run on Google Colab (GPU T4):**
# 1. Upload this `sxodim_agent.py` file to a Colab session.
# 2. Set secrets in Colab Secrets (or a local `.env`): `OPENAI_API_KEY`, `HF_TOKEN`.
# 3. `pip install jupytext` -> `jupytext --to notebook sxodim_agent.py`.
# 4. Open `sxodim_agent.ipynb` -> **Runtime -> Run all**.
# 5. Save the notebook together with the cell outputs.
#
# The code mirrors the studied template (Unsloth + TRL `ORPOTrainer`). Every
# deviation from the template is marked with a `# CHANGED:` / `# ADDED:` comment.

# %%
# ============================================================
# 1. INSTALL DEPENDENCIES
# Purpose: common libraries + the pinned Unsloth/TRL (ORPO) stack.
# ============================================================
# CHANGED: install via subprocess (not `!pip`) so the file passes the local
# `python -m py_compile` check. On Colab it runs exactly the same.
import subprocess


def _sh(cmd: str):
    print(">>", cmd)
    subprocess.run(cmd, shell=True, check=True)


INSTALL_DEPS = True  # set to False on a re-run if everything is already installed.
if INSTALL_DEPS:
    _sh("pip install --upgrade -qqq uv")
    # Common dependencies (data-prep, scraping, metrics, plotting).
    _sh("uv pip install -q --system "
        "openai datasets huggingface_hub accelerate pandas tqdm matplotlib "
        "python-dotenv requests")
    # ADDED: pinned Unsloth stack (as in the template). Order matters.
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

# CRITICAL (unsloth #2797): import Unsloth FIRST — before trl / transformers / peft.
# Unsloth patches those libraries on import; if trl is imported first, its
# ORPOConfig/ORPOTrainer are built on the un-patched classes (e.g. eos_token gets
# replaced with the '<EOS_TOKEN>' sentinel that isn't in the Llama vocab) and
# training crashes. Unsloth first = fixed. Unsloth also prints a warning otherwise.
from unsloth import FastLanguageModel  # fast 4-bit loader/trainer — MUST be imported first

import torch
import requests
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

from openai import OpenAI
from datasets import Dataset
from huggingface_hub import login

# ADDED: ORPO instead of SFT — take the preference trainer from TRL (AFTER unsloth!).
from trl import ORPOConfig, ORPOTrainer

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

    # ---- Models ----
    # CHANGED: base model — Llama-3.1-8B Instruct (Unsloth 4-bit).
    "base_model_unsloth": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    # gpt-5-mini: data structuring, primary agent, pair generation, judge.
    "openai_model": "gpt-5-mini",

    # ---- Scraping (Jina Reader, "Rich ~80") ----
    "jina_prefix": "https://r.jina.ai/",
    "cache_dir": "raw",         # cache of downloaded pages (by URL) — survives restart
    "sleep_sec": 0.7,           # pause between Jina requests
    "max_events": 80,           # cap on unique events
    "raw_md_path": "sxodim_raw.md",
    "data_path": "sxodim_data.json",
    # ADDED: if text has no age, read the badge off the poster (gpt-5-mini vision).
    "age_vision_fallback": True,

    # ---- Preference dataset (ORPO) ----
    "num_pref_examples": 300,
    "pref_batch": 5,            # examples per gpt-5-mini call
    "pref_events_per_prompt": 4,
    "orpo_dataset_path": "sxodim_orpo_dataset.json",

    # ---- Training (ORPO) ----
    "num_epochs": 3,
    "batch_size": 2,
    "gradient_accumulation": 4,
    "learning_rate": 5e-6,      # ORPO usually lower than SFT
    "beta": 0.25,               # CHANGED 0.1->0.25: weight the preference term harder
    "max_length": 2048,         # CHANGED 1024->2048: also = max_seq_length at load (§9); no truncation
    "max_prompt_length": 1280,  # CHANGED 640->1280: room for event-rich prompts inside 2048

    # ---- LoRA ----
    "lora_r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0,

    # ---- Output files ----
    "output_dir": "orpo_output",
    "local_model_dir": "sxodim_friendly_lora",
    "loss_curve_path": "loss_curve.png",
    "comparison_csv": "model_comparison.csv",
    "examples_md": "agent_examples.md",
}

DATASET_REPO = f"{CONFIG['hf_username']}/{CONFIG['dataset_name']}"
MODEL_REPO = f"{CONFIG['hf_username']}/{CONFIG['model_name']}"

# Auto-select precision (T4 does not support bf16 -> fp16).
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
USE_FP16 = torch.cuda.is_available() and not USE_BF16
print(f"Dataset repo: {DATASET_REPO}")
print(f"Model repo:   {MODEL_REPO}")
print(f"USE_BF16: {USE_BF16} | USE_FP16: {USE_FP16}")

# The 6 questions from the assignment — used for the agent and the model comparison.
# NOTE: kept in Russian on purpose — these are real user queries for an Almaty guide.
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
# Purpose: read keys from Colab Secrets (userdata) with a .env fallback.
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
    # 2) environment variable / .env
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
    print("HF: HF_TOKEN not found (Hub push will be skipped).")

client = OpenAI()  # reads OPENAI_API_KEY from the environment
print("OpenAI client ready.")

# %%
# ============================================================
# 5. SCRAPE sxodim.com/almaty (ADDED — Jina Reader, "Rich ~80")
# Purpose: collect event links from timing/theme feeds, then download the event
#          pages. Everything via Jina Reader -> markdown, with cache and pauses.
# ============================================================
CACHE_DIR = Path(CONFIG["cache_dir"])
CACHE_DIR.mkdir(exist_ok=True)


def fetch_markdown(url: str, retries: int = 1) -> str:
    """GET https://r.jina.ai/<url> -> markdown. Cache by URL, sleep, retry."""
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


# TIMING feeds -> timeframe tag. "month" is a date range (built on the fly).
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
# Theme feeds -> category tag.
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


# --- Pass 1: collect event links + timeframe/category tags ---
events = {}         # url -> {"url", "timeframes": set, "categories": set}
raw_parts = []
for _tf, _url in TIMING_FEEDS.items():
    md = fetch_markdown(_url)
    raw_parts.append(f"\n\n===== TIMING FEED: {_tf} =====\n" + md[:1500])
    found = _event_urls(md)
    for eu in found:
        events.setdefault(eu, {"url": eu, "timeframes": set(), "categories": set()})["timeframes"].add(_tf)
    print(f"timing '{_tf}': {len(found)} events (total {len(events)})")

for _cat, _url in CATEGORY_FEEDS.items():
    md = fetch_markdown(_url)
    found = _event_urls(md)
    for eu in found:
        events.setdefault(eu, {"url": eu, "timeframes": set(), "categories": set()})["categories"].add(_cat)
    print(f"category '{_cat}': {len(found)} events (total {len(events)})")

event_list = list(events.values())[:CONFIG["max_events"]]
Path(CONFIG["raw_md_path"]).write_text("".join(raw_parts), encoding="utf-8")
print(f"\nUnique events total: {len(events)} | taking: {len(event_list)}")
print("---- fragment of parsed data (sxodim_raw.md) ----")
print("".join(raw_parts)[:800])

# %%
# ============================================================
# 6. STRUCTURE -> JSON (gpt-5-mini)
# Purpose: extract clean fields from each event page's markdown.
#          A combined string ("от 8000 тенге, 18 июля 19:30, ул. ...") is parsed
#          by the model, since it contains internal commas.
# ============================================================
STRUCTURE_PROMPT = """You are a precise event-listing parser. Below is the markdown of \
ONE event page from sxodim.com. Extract the data of the MAIN event (the title at the top \
of the page), ignoring menus, ads, similar events, tags and comments.

Return STRICT JSON:
{{"title": "...", "date": "...", "time": "...", "location": "...", "price": "...", "age_restriction": "...", "description": "..."}}

Rules:
- If a field is missing, use an empty string "".
- "price" — as shown on the site (e.g. "от 8000 тенге" or "бесплатно").
- "location" — venue and address.
- "age_restriction" — the site's "Возрастное ограничение" if present (e.g. "18+",
  "16+", "6+", "0+"); "" if not stated. Do NOT fold it into the description.
- "description" — 1-2 sentences on the essence of the event.
- Keep title / location / price / description in RUSSIAN (the source site is Russian).

MARKDOWN:
\"\"\"{md}\"\"\""""


def gpt_json(prompt: str, max_tokens: int = 900, reasoning_effort: str = "minimal"):
    """Call gpt-5-mini with strict JSON. No custom temperature; defensive parse.
    CHANGED: reasoning_effort defaults to "minimal" — gpt-5-mini is a reasoning model
    and max_completion_tokens caps reasoning + output together, so default "medium"
    effort can burn the whole budget and return "" (empty content -> json.loads fails).
    Pass reasoning_effort=None/"" to fall back to the API default."""
    kwargs = dict(
        model=CONFIG["openai_model"],
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        max_completion_tokens=max_tokens,
    )
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    try:
        resp = client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ""
        if not content.strip():
            # Empty almost always = reasoning ate the whole budget (finish=length).
            print(f"  gpt_json: empty content (finish={resp.choices[0].finish_reason}) "
                  f"— raise max_tokens or lower reasoning_effort")
            return None
        return json.loads(content)
    except Exception as exc:
        print(f"  gpt_json error: {exc}")
        return None


def _clean_detail(md: str) -> str:
    if "Markdown Content:" in md:
        md = md.split("Markdown Content:", 1)[1]
    # Russian boilerplate markers on sxodim event pages — cut everything after them.
    for cut in ("### Комментарии", "Дата публикации:", "Я пойду!", "Отметьтесь и расскажите"):
        if cut in md:
            md = md.split(cut, 1)[0]
    # CHANGED: keep more of the tail — the age line ("Возрастное ограничение: 18+")
    # sits right before "Дата публикации:", after the description, so a tight cap
    # could clip it on long-description events.
    return md.strip()[:6000]


# ADDED: deterministic age fallback — sxodim always prints "Возрастное
# ограничение: NN+" near the page end. Regex the FULL markdown so we recover it
# even when a long description clips it from the truncated text the model sees.
_AGE_RE = re.compile(r"Возрастн\w*\s+ограничени\w*[:\s]*?(\d{1,2})\s*\+", re.IGNORECASE)


def _extract_age(full_md: str) -> str:
    m = _AGE_RE.search(full_md)
    return f"{m.group(1)}+" if m else ""


# ADDED: poster-vision fallback for age badges baked into the image only. The hero
# poster is the first sxodim /uploads/ image that is NOT a _220x132 related-thumbnail.
_BANNER_RE = re.compile(r"https://sxodim\.com/uploads/[^\s)]+?\.(?:jpg|jpeg|png|webp)", re.IGNORECASE)


def _banner_url(full_md: str) -> str:
    for u in _BANNER_RE.findall(full_md):
        if "_220x132" not in u:      # skip related-event thumbnails
            return u
    return ""


def _age_from_banner(url: str) -> str:
    """Ask gpt-5-mini (multimodal) to read an age badge off the poster. Never raises."""
    prompt = ('If this event poster shows an age-restriction badge (e.g. 18+, 21+, 16+, '
              '6+, 0+), return it. Reply STRICT JSON: {"age": "NN+"} or {"age": ""}.')
    try:
        resp = client.chat.completions.create(
            model=CONFIG["openai_model"],
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": url}},
            ]}],
            response_format={"type": "json_object"},
            max_completion_tokens=300,
        )
        return (json.loads(resp.choices[0].message.content).get("age") or "").strip()
    except Exception as exc:
        print(f"  vision age error: {exc}")
        return ""


# --- Pass 2: download event pages and structure them ---
DATA = []
_seen_titles = set()
for e in tqdm(event_list, desc="structuring"):
    raw_md = fetch_markdown(e["url"])
    detail = _clean_detail(raw_md)
    if not detail:
        continue
    # CHANGED: minimal reasoning — this is mechanical field extraction, so minimal
    # effort keeps quality and cuts per-call latency (§8 pref-gen stays at default).
    obj = gpt_json(STRUCTURE_PROMPT.format(md=detail), reasoning_effort="minimal")
    if not obj or not obj.get("title"):
        continue
    title = obj["title"].strip()
    if title.lower() in _seen_titles:
        continue
    _seen_titles.add(title.lower())
    date_str = obj.get("date", "").strip()
    if obj.get("time", "").strip():
        date_str = (date_str + " " + obj["time"].strip()).strip()
    # Age chain: model text -> regex over full page -> poster-vision (last resort).
    age = obj.get("age_restriction", "").strip() or _extract_age(raw_md)
    if not age and CONFIG["age_vision_fallback"]:
        _bu = _banner_url(raw_md)
        if _bu:
            age = _age_from_banner(_bu)
    DATA.append({
        "title": title,
        "category": ", ".join(sorted(e["categories"])) or "event",
        "timeframe": ", ".join(sorted(e["timeframes"])),
        "date": date_str,
        "location": obj.get("location", "").strip(),
        "price": obj.get("price", "").strip(),
        # ADDED: age restriction — model text -> regex -> poster-vision (see age chain above).
        "age_restriction": age,
        "description": obj.get("description", "").strip(),
        "url": e["url"],
    })

with open(CONFIG["data_path"], "w", encoding="utf-8") as f:
    json.dump(DATA, f, ensure_ascii=False, indent=2)
print(f"\nStructured events: {len(DATA)} -> {CONFIG['data_path']}")
print("---- example of a structured event ----")
print(json.dumps(DATA[0], ensure_ascii=False, indent=2) if DATA else "no data")

# %%
# ============================================================
# 7. AGENT (gpt-5-mini) + shared retrieval
# Purpose: pick relevant events for a question (filter by timeframe/category)
#          and feed them identically to both models (gpt-5-mini and Llama).
# ============================================================
def format_event(e: dict) -> str:
    parts = [e["title"]]
    if e["date"]:
        parts.append(e["date"])
    if e["location"]:
        parts.append(e["location"])
    if e["price"]:
        parts.append(e["price"])
    # ADDED: surface the age limit so both agents can respect it (e.g. kids queries).
    if e.get("age_restriction"):
        parts.append(e["age_restriction"])
    line = "- " + " | ".join(parts)
    if e["description"]:
        line += f"\n  {e['description']}"
    return line


# Simple "question keyword -> filter" mapping ("minimum magic").
# NOTE: the hint substrings stay in Russian — they match Russian user questions
# and Russian event text.
_TF_HINTS = [("выходн", "weekend"), ("сегодня", "today"), ("недел", "week"), ("месяц", "month")]
_CAT_HINTS = [("концерт", "concert"), ("театр", "theatre"), ("спектакл", "theatre"),
              ("ребен", "kids"), ("ребён", "kids"), ("дет", "kids"), ("выставк", "exhibition"),
              ("поесть", "food"), ("еда", "food"), ("ресторан", "food"), ("покушать", "food"),
              ("спорт", "sport"), ("фестивал", "festival"), ("стендап", "standup"),
              ("кино", "cinema"), ("фильм", "cinema")]


def retrieve_events(question: str, data=None, k: int = None):
    # CHANGED: default k -> pref_events_per_prompt (=4) so inference feeds the SAME
    # prompt shape the model trained on. The old k=8 (~1100+ tokens) both overflowed
    # max_seq_length (truncation) and shifted the prompt distribution -> the tuned
    # Llama hallucinated events. Callers (ask_gpt_agent/ask_llama) pass no k.
    data = DATA if data is None else data
    if k is None:
        k = CONFIG["pref_events_per_prompt"]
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


# CHANGED: system prompt written in English, but the model is told to answer in
# Russian (this is an Almaty guide for Russian-speaking users).
AGENT_SYSTEM = (
    "You are an Almaty 'where to go' guide. For the user's question, recommend "
    "where to go, relying ONLY on the list of events below. Be helpful and "
    "specific: name the events, dates, venues and prices. Do not invent events. "
    "Mind age restrictions — e.g. never suggest an 18+ event when asked about a "
    "child. Always answer in Russian."
)


def build_user_msg(question: str, evs) -> str:
    ctx = "\n".join(format_event(e) for e in evs)
    return f"Question: {question}\n\nCurrent events:\n{ctx}"


def ask_gpt_agent(question: str) -> str:
    evs = retrieve_events(question)
    msgs = [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": build_user_msg(question, evs)},
    ]
    # CHANGED: gpt-5-mini is a reasoning model — max_completion_tokens caps
    # reasoning + output together. Without an effort hint it thinks "medium" and can
    # burn the whole budget, returning "" (empty answer). "minimal" effort + headroom
    # keeps the visible answer, mirroring the Section 6 structuring call. Guard the
    # content (never .strip() None) and retry once if the first reply is empty.
    text = ""
    for _ in range(2):
        resp = client.chat.completions.create(
            model=CONFIG["openai_model"],
            messages=msgs,
            reasoning_effort="minimal",
            max_completion_tokens=800,
        )
        text = (resp.choices[0].message.content or "").strip()
        if text:
            break
    return text


print("==== gpt-5-mini agent answers to the 6 assignment questions ====\n")
for _q in TEST_QUESTIONS:
    print(f"❓ {_q}")
    print(ask_gpt_agent(_q))
    print("-" * 60)

# %%
# ============================================================
# 8. BUILD ORPO PREFERENCE DATASET (gpt-5-mini) [BONUS]
# Purpose: for "where to go" questions, generate pairs:
#          chosen = friendly answer, rejected = dry. With event context so
#          training matches inference (grounded).
# ============================================================
PREF_PROMPT = """You are helping collect training data for a friendly Almaty guide.

Here are a few real events:
{events}

Invent {n} DIFFERENT realistic user questions in the "where to go" style
(weekend, a date, with a child, a concert, food, what's new, etc.).
For each question write two answers, based on the events above.
Write EVERYTHING (the questions and both answers) in RUSSIAN:
- "friendly_answer": warm, lively, with emoji and exclamations, informal "ты",
  with concrete events and a small personal tip, ending with an inviting question.
- "dry_answer": dry, formal, emotionless list with no emoji.

Return STRICT JSON: {{"examples": [{{"question": "...", "friendly_answer": "...", "dry_answer": "..."}}]}}"""

random.seed(42)
orpo_rows = []
pref_preview = []
_pbar = tqdm(total=CONFIG["num_pref_examples"], desc="pref pairs")
_fails = 0   # ADDED: consecutive-failure guard so a bad API state can't loop forever.
while len(orpo_rows) < CONFIG["num_pref_examples"]:
    sample = random.sample(DATA, min(CONFIG["pref_events_per_prompt"], len(DATA)))
    ctx = "\n".join(format_event(e) for e in sample)
    # CHANGED: 2200 -> 3000. Each call returns pref_batch examples (question +
    # friendly + dry answer, all in Russian) — verbose output that needs headroom on
    # top of gpt_json's now-minimal reasoning, or the JSON comes back empty/truncated.
    obj = gpt_json(PREF_PROMPT.format(events=ctx, n=CONFIG["pref_batch"]), max_tokens=3000)
    if not obj:
        _fails += 1
        if _fails >= 15:
            raise RuntimeError("pref-gen: 15 consecutive empty/failed gpt_json calls — "
                               "check OPENAI_API_KEY / raise max_tokens before rerunning.")
        continue
    _fails = 0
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
print(f"\nORPO examples: {len(orpo_rows)} -> {CONFIG['orpo_dataset_path']}")
print("---- example pair (friendly vs dry) ----")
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
    optim="adamw_8bit",              # low VRAM on T4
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
    gradient_checkpointing=False,    # Unsloth already enabled it in get_peft_model
    seed=42,
)
print("ORPO config ready.")

# %%
# ============================================================
# 12. CREATE ORPO TRAINER  (mirrors template §22)
# ============================================================
# NOTE: trl==0.22.2 accepts tokenizer=. If the version complains, replace it with
# processing_class=tokenizer.  # CHANGED (if needed)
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
# 14. SAVE MODEL (LoRA adapter)
# ============================================================
orpo_trainer.save_model(CONFIG["local_model_dir"])
tokenizer.save_pretrained(CONFIG["local_model_dir"])
print(f"Saved LoRA adapter -> {CONFIG['local_model_dir']}")
# Optional: push to Hub (uncomment if HF_TOKEN is available)
# model.push_to_hub(MODEL_REPO); tokenizer.push_to_hub(MODEL_REPO)

# %%
# ============================================================
# 15. HEAD-TO-HEAD COMPARISON — gpt-5-mini vs base-Llama vs ORPO-Llama [BONUS]
# Purpose: on the same questions and events, compare three answers.
#          base-Llama is obtained via model.disable_adapter() — no second 8B load.
# ============================================================
FastLanguageModel.for_inference(model)

_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿←-⇿⬀-⯿]")


def friendliness(text: str) -> int:
    """Simple 'friendliness' heuristic: emoji, exclamations, warm words."""
    # NOTE: the warm words stay in Russian — they match the Russian answers.
    warm = sum(w in text.lower() for w in
               ["привет", "рекоменд", "советую", "обязательно", "классн",
                "отличн", "здорово", "любим", "тебе", "тебя"])
    return text.count("!") + 2 * len(_EMOJI_RE.findall(text)) + warm


def ask_llama(question: str, use_adapter: bool = True, max_new_tokens: int = 512) -> str:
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
    with model.disable_adapter():   # BASE-model behavior without a second load
        return _gen()


JUDGE_PROMPT = """User question: "{q}"

Three answers from an Almaty guide:
A (gpt-5-mini): {a}
B (base Llama): {b}
C (ORPO-Llama): {c}

Evaluate them. Return STRICT JSON:
{{"friendliest": "A|B|C", "best_overall": "A|B|C", "comment": "1 short sentence"}}"""

comparison = []
for _q in TEST_QUESTIONS:
    a = ask_gpt_agent(_q)
    b = ask_llama(_q, use_adapter=False)   # base
    c = ask_llama(_q, use_adapter=True)    # ORPO
    # CHANGED: minimal reasoning + more headroom so the judge's JSON verdict isn't
    # starved to empty (same reasoning-token issue as the agent above).
    verdict = gpt_json(JUDGE_PROMPT.format(q=_q, a=a, b=b, c=c),
                       max_tokens=500, reasoning_effort="minimal") or {}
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
    print(f"  judge: friendliest={verdict.get('friendliest','')}  best={verdict.get('best_overall','')}")

comp_df = pd.DataFrame(comparison)
comp_df.to_csv(CONFIG["comparison_csv"], index=False)
print(f"\nMean friendliness -> gpt5mini={comp_df.friend_gpt.mean():.1f}  "
      f"base={comp_df.friend_base.mean():.1f}  orpo={comp_df.friend_orpo.mean():.1f}")
print(f"Saved: {CONFIG['comparison_csv']}")
print(comp_df[["question", "friend_base", "friend_orpo", "friendliest", "best_overall"]].to_string(index=False))

# %%
# ============================================================
# 16. WRITE agent_examples.md (5+ dialogues, three models stacked per question)
# CHANGED: show all three answers (gpt-5-mini, base Llama, ORPO-Llama) with each
# model's friendliness inline, so the base->ORPO fine-tuning effect is visible.
# ============================================================
_lines = ["# Dialogue examples with the Almaty \"where to go\" agent\n\n",
          "Each question is answered by three models on the **same retrieved events**: the "
          "primary **gpt-5-mini** agent, **base Llama** (before ORPO), and **ORPO-Llama** "
          "(after friendliness fine-tuning). *Friendliness* is a heuristic (exclamations + "
          "emoji + warm words); the verdict is from a gpt-5-mini judge.\n"]
for _i, row in enumerate(comparison, 1):
    _lines.append(f"\n## {_i}. {row['question']}\n")
    _lines.append(f"\n**🤖 gpt-5-mini** · friendliness {row['friend_gpt']}\n\n{row['gpt5mini']}\n")
    _lines.append(f"\n**🦙 base Llama (before ORPO)** · friendliness {row['friend_base']}\n\n{row['base_llama']}\n")
    _lines.append(f"\n**✨ ORPO-Llama (after ORPO)** · friendliness {row['friend_orpo']}\n\n{row['orpo_llama']}\n")
    _lines.append(f"\n> **Judge:** friendliest — {row['friendliest']}, best overall — "
                  f"{row['best_overall']}. {row['judge_comment']}\n")
    _lines.append(f">\n> Friendliness base → ORPO: {row['friend_base']} → {row['friend_orpo']}.\n")
    _lines.append("\n---\n")
Path(CONFIG["examples_md"]).write_text("".join(_lines), encoding="utf-8")
print(f"Saved: {CONFIG['examples_md']} ({len(comparison)} dialogues)")

# Final VRAM cleanup.
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print("Done.")
