import os
from dotenv import load_dotenv
import litellm

load_dotenv()

models = [
    "groq/llama-3.1-8b-instant",
    "groq/llama-3.3-70b-versatile",
    "anthropic/claude-haiku-4-5-20251001",
]

for model in models:
    response = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "Say hello in one sentence."}]
    )
    print(f"{model}: {response.choices[0].message.content}")