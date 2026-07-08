# Sxodim Agent — "Where to go in Almaty"

An agent that scrapes [sxodim.com/almaty](https://sxodim.com/almaty), structures the
events and places, and recommends where to go in Almaty. As a bonus, a model is
fine-tuned with **ORPO** so the answers sound warmer and friendlier.

> The agent answers in **Russian** (the target audience is Almaty locals), so the
> prompts, test questions, and generated answers are intentionally kept in Russian.
> Everything else — code, comments, and docs — is in English.

## Overview

The project implements a full pipeline: scraping the site, structuring the data into
JSON, a chat agent, and (bonus) fine-tuning the answer style with ORPO.

**Pipeline:**

1. **Scraping** — pages of `sxodim.com/almaty` are read through **Jina Reader**
   (`https://r.jina.ai/<url>` → markdown): 4 time-based feeds (today, this week,
   this weekend, this month) and ~10 thematic feeds (concerts, theatre, kids,
   exhibitions, restaurants, entertainment, etc.), plus each event's detail page for
   the description. Requests run sequentially with pauses and a per-URL cache →
   `sxodim_raw.md`.
2. **Structuring** — from the markdown, **gpt-5-mini** extracts events and places
   into structured JSON (fields: title, category, timeframe, date, location, price,
   age_restriction, description, url) → `sxodim_data.json`. The age restriction is
   captured robustly through a fallback chain: the model reads it from the page text,
   a regex recovers it from the full page if a long description clipped it, and — as a
   last resort for posters that show the badge only as an image — gpt-5-mini vision
   reads it off the event poster.
3. **Agent** — questions such as "Куда сходить на выходных?", "Посоветуй место для
   свидания", "Куда сводить ребёнка?" are answered by **two models** over the same
   retrieved events from `sxodim_data.json`: the primary agent **gpt-5-mini** and a
   fine-tuned **ORPO Llama** model.
4. **Bonus (ORPO)** — a preference dataset of synthetic "friendly answer / dry answer"
   pairs (grounded in real events) is built, and
   `Meta-Llama-3.1-8B-Instruct` (4-bit) is fine-tuned with **ORPO** (Unsloth + TRL
   `ORPOTrainer`). Finally, a **head-to-head comparison**: gpt-5-mini, base Llama, and
   ORPO Llama answer the same questions, scored on friendliness and by a gpt-5-mini
   **judge** (which answered best and warmest), plus a training loss curve.

## Files

| File | Description |
| --- | --- |
| `sxodim_agent.py` | Main script in percent format (`# %%`). |
| `sxodim_agent.ipynb` | Notebook generated from the script, with all outputs. |
| `sxodim_data.json` | Structured events and places after scraping. |
| `agent_examples.md` | 5+ dialogues: gpt-5-mini, base Llama, and ORPO Llama answers stacked per question (base vs ORPO shows the fine-tuning effect), with the judge's verdict. |
| `requirements.txt` | Dependencies. |

## Run (Google Colab, GPU T4)

1. Upload `sxodim_agent.py` to the Colab session.
2. Set the secrets via Colab Secrets or a local `.env`:
   `OPENAI_API_KEY`, `HF_TOKEN` (optionally `HF_USERNAME` for pushing to the Hub).
3. Convert the script to a notebook:
   ```bash
   pip install jupytext
   jupytext --to notebook sxodim_agent.py
   ```
4. Open `sxodim_agent.ipynb` → **Runtime → Run all**.
5. Save the notebook together with the cell outputs.

## What the notebook shows

1. A fragment of the scraped data (parser output).
2. The structured `sxodim_data.json` (events and places).
3. 5+ questions to the agent and its answers.
4. **Bonus:** the head-to-head comparison table — gpt-5-mini, base Llama, and
   ORPO Llama on the same questions, with a per-question winner
   (`model_comparison.csv`), and the training loss curve (`loss_curve.png`) via
   matplotlib.

## Secrets

`OPENAI_API_KEY` and `HF_TOKEN` are stored in a local `.env` (git-ignored) or in
Colab Secrets. Do not add them to version control.

## Stack

Python · Jina Reader (scraping) · OpenAI API (gpt-5-mini) · Unsloth · TRL
(`ORPOTrainer`) · Transformers · PyTorch · Hugging Face Datasets · matplotlib.
