import os
import time
import pandas as pd
import litellm
from dotenv import load_dotenv

load_dotenv()

# Load results from Week 1
df = pd.read_csv("results.csv")

# ── Metric 1: Response Length ──────────────────────────────
def get_word_count(text):
    if not isinstance(text, str):
        return 0
    return len(text.split())

df["word_count"] = df["answer"].apply(get_word_count)

# ── Metric 2: Keyword Relevance ────────────────────────────
def keyword_relevance(question, answer):
    if not isinstance(answer, str):
        return 0.0
    # Extract meaningful words from question (ignore short filler words)
    stopwords = {"what", "is", "the", "a", "an", "of", "in", "to", "how", "who", "was", "are", "between", "and", "it"}
    keywords = [w.lower() for w in question.split() if w.lower() not in stopwords]
    if not keywords:
        return 0.0
    answer_lower = answer.lower()
    matched = sum(1 for k in keywords if k in answer_lower)
    return round(matched / len(keywords), 2)

df["keyword_relevance"] = df.apply(
    lambda row: keyword_relevance(row["question"], row["answer"]), axis=1
)

# ── Metric 3: LLM-as-Judge ─────────────────────────────────
def llm_judge(question, answer):
    if not isinstance(answer, str) or answer.strip() == "":
        return 0

    prompt = f"""You are an expert evaluator. Score the following answer to a question on a scale of 1 to 10.

Question: {question}
Answer: {answer}

Scoring criteria:
- 9-10: Complete, accurate, clear and well explained
- 7-8: Mostly correct with minor gaps
- 5-6: Partially correct or missing key details
- 3-4: Vague or mostly incorrect
- 1-2: Wrong or completely irrelevant

Respond with ONLY a single integer between 1 and 10. Nothing else."""

    try:
        response = litellm.completion(
            model="anthropic/claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=5,
        )
        score = int(response.choices[0].message.content.strip())
        return score
    except:
        return -1

print("Running LLM-as-judge scoring... this will take a few minutes")
scores = []
for i, row in df.iterrows():
    print(f"Scoring {i+1}/{len(df)}: {row['model']} | {row['question'][:40]}...")
    score = llm_judge(row["question"], row["answer"])
    scores.append(score)
    time.sleep(0.3)  # avoid rate limiting

df["llm_judge_score"] = scores

# ── Save Results ───────────────────────────────────────────
df.to_csv("results_scored.csv", index=False)
print("\n✅ Done! Saved to results_scored.csv")

# ── Summary ────────────────────────────────────────────────
print("\n📊 Average scores by model:")
summary = df.groupby("model")[["word_count", "keyword_relevance", "llm_judge_score", "latency_seconds"]].mean().round(2)
print(summary)