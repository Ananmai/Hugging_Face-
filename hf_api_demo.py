"""
hf_api_demo.py
──────────────
Demonstrates how to call Hugging Face models via the Inference API.
Covers three tasks: Sentiment Analysis, Text Summarization, Question Answering.

Requirements:  pip install requests
"""

import os
import sys
import requests
from dotenv import load_dotenv

load_dotenv()

# Force UTF-8 output on Windows terminals
sys.stdout.reconfigure(encoding="utf-8")

# ─── 1. API KEY SETUP ──────────────────────────────────────────────────────────
#  Get your free token at: https://huggingface.co/settings/tokens
HF_TOKEN = os.getenv("HF_TOKEN")
HEADERS  = {"Authorization": f"Bearer {HF_TOKEN}"}
ROUTER   = "https://router.huggingface.co/hf-inference/models"


# ─── HELPER ───────────────────────────────────────────────────────────────────
def call_model(model: str, payload: dict) -> dict | list:
    """Send input text to a Hugging Face model and return the JSON response."""
    url      = f"{ROUTER}/{model}"
    response = requests.post(url, headers=HEADERS, json=payload, timeout=30)
    response.raise_for_status()        # raises an error for 4xx / 5xx status codes
    return response.json()


# ─── TASK 1: SENTIMENT ANALYSIS ───────────────────────────────────────────────
def sentiment_analysis(text: str) -> None:
    print("\n" + "=" * 55)
    print("[TASK 1] Sentiment Analysis")
    print("=" * 55)
    print(f"Input : {text}")

    data    = call_model(
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        {"inputs": text},
    )
    results = data[0] if isinstance(data[0], list) else data
    top     = max(results, key=lambda x: x["score"])

    print(f"Result: {top['label'].upper()}  ({round(top['score'] * 100, 1)}% confidence)")
    print("All scores:")
    for r in sorted(results, key=lambda x: -x["score"]):
        bar = "#" * int(r["score"] * 20)
        print(f"  {r['label']:10s}  {bar:20s}  {round(r['score']*100,1)}%")


# ─── TASK 2: TEXT SUMMARIZATION ───────────────────────────────────────────────
def summarize(text: str) -> None:
    print("\n" + "=" * 55)
    print("[TASK 2] Text Summarization")
    print("=" * 55)
    print(f"Input : {text[:80]}...")

    data    = call_model("facebook/bart-large-cnn", {"inputs": text})
    summary = data[0]["summary_text"] if isinstance(data, list) else data["summary_text"]

    print(f"Summary:\n  {summary}")


# ─── TASK 3: QUESTION ANSWERING ───────────────────────────────────────────────
def question_answering(context: str, question: str) -> None:
    print("\n" + "=" * 55)
    print("[TASK 3] Question Answering")
    print("=" * 55)
    print(f"Context  : {context[:80]}...")
    print(f"Question : {question}")

    data       = call_model(
        "deepset/roberta-base-squad2",
        {"inputs": {"question": question, "context": context}},
    )
    answer     = data.get("answer", "No answer found")
    confidence = round(data.get("score", 0) * 100, 1)

    print(f"Answer   : {answer}  (confidence: {confidence}%)")


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # --- Task 1: Sentiment ---
    sentiment_analysis("I absolutely love this product! It exceeded all my expectations.")
    sentiment_analysis("The delivery was late and the item arrived damaged. Very disappointed.")

    # --- Task 2: Summarization ---
    long_text = (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. "
        "It is named after the engineer Gustave Eiffel, whose company designed and built the tower "
        "from 1887 to 1889 as the centerpiece of the 1889 World's Fair. The tower is 330 metres "
        "tall, about the same height as an 81-storey building, and the tallest structure in Paris. "
        "During its construction, the Eiffel Tower surpassed the Washington Monument to become the "
        "tallest man-made structure in the world."
    )
    summarize(long_text)

    # --- Task 3: Question Answering ---
    context  = (
        "Python is a high-level, general-purpose programming language. "
        "Its design philosophy emphasises code readability with the use of significant indentation. "
        "Python was created by Guido van Rossum and first released in 1991."
    )
    question_answering(context, "Who created Python?")
    question_answering(context, "When was Python first released?")

    print("\nDone!")
