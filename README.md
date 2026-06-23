# LLM Evaluation Framework

A framework for benchmarking large language models across QA tasks using automated scoring metrics and an interactive dashboard.

## Models Evaluated
- Claude Haiku (Anthropic)
- Llama 3.1 8B (Groq)
- Llama 3.3 70B (Groq)

## Metrics
- **LLM-as-Judge Scoring** — Claude scores each response 1–10 on quality
- **Keyword Relevance** — measures how well answers address the question
- **Response Length** — word count analysis per model
- **Latency** — average response time per model

## Key Findings
| Model | Quality (LLM Judge) | Avg Latency |
|---|---|---|
| Claude Haiku | 9.05/10 | 2.84s |
| Llama 3.3 70B | 8.55/10 | 0.91s |
| Llama 3.1 8B | 8.30/10 | 0.59s |

> Llama 3.3 70B hits a sweet spot — near Claude-level quality at 3x the speed.

## Stack
Python · LiteLLM · Streamlit · Plotly · Pandas · Anthropic API · Groq API

## Run Locally
```bash
git clone https://github.com/Man1shC/llm-eval-framework
cd llm-eval-framework
pip install -r requirements.txt
streamlit run dashboard.py
```

## Project Structure
```
llm-eval-framework/
├── evaluator.py        # runs all models across question dataset
├── scorer.py           # computes metrics + LLM-as-judge scoring
├── dashboard.py        # streamlit dashboard
├── results.csv         # raw model responses
└── results_scored.csv  # responses with scores
```