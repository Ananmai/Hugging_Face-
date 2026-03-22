"""
AI Playground — Hugging Face + Gradio
Tabs: Sentiment Analysis | Question Answering | Summarization
Uses Hugging Face Inference API (confirmed working on free tier)
"""

import os
import requests
import gradio as gr
from dotenv import load_dotenv

load_dotenv()

# ─── API Setup ──────────────────────────────────────────────────────────────────
# Token is read from Space Secrets for security
HF_TOKEN = os.environ.get("HF_TOKEN")
HEADERS  = {"Authorization": f"Bearer {HF_TOKEN}" if HF_TOKEN else ""}
BASE_URL = "https://router.huggingface.co/hf-inference/models"

# ─── API Helper ───────────────────────────────────────────────────────────────
def hf_api_call(model_id: str, payload: dict):
    """Generic helper for HF Inference API calls."""
    if not HF_TOKEN:
        return {"error": "HF_TOKEN not found in environment secrets."}
    
    try:
        url = f"{BASE_URL}/{model_id}"
        response = requests.post(url, headers=HEADERS, json=payload, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code
        try:
            msg = e.response.json().get("error", str(e))
        except:
            msg = str(e)
        return {"error": f"API {status}: {msg}"}
    except Exception as e:
        return {"error": str(e)}

# ─── Task 1: Sentiment ───────────────────────────────────────────────────────
def analyse_sentiment(text: str):
    if not text.strip(): return "⚠️ Please enter text.", "", ""
    
    model = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    data = hf_api_call(model, {"inputs": text[:512]})
    
    if "error" in data: return f"❌ {data['error']}", "", ""
    
    results = data[0] if isinstance(data[0], list) else data
    top = max(results, key=lambda x: x["score"])
    label = top["label"].lower()
    score = round(top["score"] * 100, 1)
    
    icon = {"positive": "😊", "negative": "😟", "neutral": "😐"}.get(label, "🤔")
    bar  = "█" * int(score // 10) + "░" * (10 - int(score // 10))
    
    table = "| Sentiment | Score |\n|-----------|-------|\n"
    for r in sorted(results, key=lambda x: -x["score"]):
        table += f"| {r['label'].capitalize()} | {round(r['score']*100,1)}% |\n"
        
    return f"## {icon} {label.capitalize()}", f"`{bar}` **{score}%** confidence", table

# ─── Task 2: Q&A ──────────────────────────────────────────────────────────────
def answer_question(context: str, question: str):
    if not context.strip() or not question.strip():
        return "⚠️ Please provide both context and question."
    
    model = "deepset/roberta-base-squad2"
    payload = {"inputs": {"question": question, "context": context}}
    data = hf_api_call(model, payload)
    
    if "error" in data: return f"❌ {data['error']}"
    
    answer = data.get("answer", "No answer found.")
    score  = round(data.get("score", 0) * 100, 1)
    
    return f"### Answer: {answer}\n\n*Confidence: {score}%*"

# ─── Task 3: Summarization ───────────────────────────────────────────────────
def summarize_text(text: str):
    if not text.strip(): return "⚠️ Please enter text to summarize."
    if len(text) < 50: return "⚠️ Text too short for summarization (min ~50 chars)."
    
    model = "facebook/bart-large-cnn"
    data = hf_api_call(model, {"inputs": text})
    
    if "error" in data: return f"❌ {data['error']}"
    
    summary = data[0].get("summary_text", "No summary generated.")
    return f"### Summary:\n{summary}"

# ─── UI Layout ─────────────────────────────────────────────────────────────────
CSS = """
#analyse-btn, #qa-btn, #sum-btn { font-size: 1.1rem; padding: 0.6rem; }
.output-box { min-height: 100px; border-radius: 8px; }
footer { visibility: hidden; }
"""

with gr.Blocks(
    title="AI Playground — Hugging Face Hub",
    theme=gr.themes.Soft(primary_hue="violet", secondary_hue="indigo"),
    css=CSS
) as demo:
    
    gr.Markdown("# 🚀 AI Playground\nMulti-Model Dashboard powered by Hugging Face Inference API")

    with gr.Tabs():
        # --- TAB 1: SENTIMENT ---
        with gr.Tab("🎭 Sentiment Analysis"):
            with gr.Row():
                with gr.Column(scale=3):
                    s_input = gr.Textbox(label="Text to Analyse", lines=5, placeholder="Enter a sentence or review...")
                    s_btn = gr.Button("Analyse Sentiment ✨", variant="primary", elem_id="analyse-btn")
                with gr.Column(scale=2):
                    s_label = gr.Markdown(elem_classes="output-box")
                    s_bar   = gr.Markdown()
                    s_table = gr.Markdown()
            s_btn.click(fn=analyse_sentiment, inputs=s_input, outputs=[s_label, s_bar, s_table])
            gr.Examples([["I love this app, it's amazing!"], ["This is the worst experience ever."]], inputs=s_input)

        # --- TAB 2: Q&A ---
        with gr.Tab("❓ Question Answering"):
            with gr.Row():
                with gr.Column(scale=3):
                    q_context = gr.Textbox(label="Context (The paragraph)", lines=6, placeholder="Paste a paragraph here...")
                    q_question = gr.Textbox(label="Your Question", placeholder="What do you want to know?")
                    q_btn = gr.Button("Find Answer 🔍", variant="primary", elem_id="qa-btn")
                with gr.Column(scale=2):
                    q_output = gr.Markdown(elem_classes="output-box")
            q_btn.click(fn=answer_question, inputs=[q_context, q_question], outputs=q_output)
            gr.Examples([["Paris is the capital of France.", "What is the capital of France?"]], inputs=[q_context, q_question])

        # --- TAB 3: SUMMARIZATION ---
        with gr.Tab("📝 Summarization"):
            with gr.Row():
                with gr.Column(scale=3):
                    sum_input = gr.Textbox(label="Long Text", lines=8, placeholder="Paste a long article here (min 50 chars)...")
                    sum_btn = gr.Button("Summarize ✨", variant="primary", elem_id="sum-btn")
                with gr.Column(scale=2):
                    sum_output = gr.Markdown(elem_classes="output-box")
            sum_btn.click(fn=summarize_text, inputs=sum_input, outputs=sum_output)
            gr.Examples([["The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889."]], inputs=sum_input)

    gr.Markdown("<p style='text-align:center; color:#888'>Powered by 🤗 Hugging Face · Build by Kinnal123</p>")

if __name__ == "__main__":
    demo.launch()
