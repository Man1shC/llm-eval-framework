import os
import time
import pandas as pd
from dotenv import load_dotenv
import litellm

load_dotenv()

# 20 general knowledge QA questions
questions = [
    "What is the capital of France?",
    "Who wrote the theory of relativity?",
    "What is machine learning?",
    "Explain the concept of overfitting in ML.",
    "What is the difference between supervised and unsupervised learning?",
    "What is a neural network?",
    "Who was the first person to walk on the moon?",
    "What is the Pythagorean theorem?",
    "Explain what an API is in simple terms.",
    "What is the difference between RAM and ROM?",
    "What causes a rainbow?",
    "What is DNA?",
    "Explain gradient descent in simple terms.",
    "What is the difference between AI and machine learning?",
    "What is a large language model?",
    "What is the speed of light?",
    "Who invented the telephone?",
    "What is the difference between precision and recall?",
    "What is transfer learning?",
    "Explain what a REST API is.",
]

models = [
    "groq/llama-3.1-8b-instant",
    "groq/llama-3.3-70b-versatile",
    "anthropic/claude-haiku-4-5-20251001",
]

results = []

for question in questions:
    for model in models:
        print(f"Running: {model} | Q: {question[:40]}...")
        start = time.time()
        try:
            response = litellm.completion(
                model=model,
                messages=[{"role": "user", "content": question}],
                max_tokens=300,
            )
            answer = response.choices[0].message.content
            latency = round(time.time() - start, 2)
            results.append({
                "question": question,
                "model": model,
                "answer": answer,
                "latency_seconds": latency,
                "status": "success"
            })
        except Exception as e:
            results.append({
                "question": question,
                "model": model,
                "answer": "",
                "latency_seconds": None,
                "status": f"error: {str(e)}"
            })

# Save to CSV
df = pd.DataFrame(results)
df.to_csv("results.csv", index=False)
print("\n✅ Done! Results saved to results.csv")
print(df.groupby("model")["latency_seconds"].mean())