---
title: AI Playground
emoji: 🤖
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: "4.44.1"
python_version: 3.11
app_file: app.py
pinned: false
license: mit
---

# 🤖 AI Playground — Hugging Face + Gradio

A beginner-friendly AI web app with **three built-in AI tools**, all powered by
free pre-trained models via the Hugging Face Inference API. No GPU required!

---

## ✨ Features

| Tab | Model Used | What it Does |
|-----|-----------|--------------|
| ✍️ Text Generation | `gpt2` | Autocompletes / continues your text |
| 💬 Sentiment Analysis | `distilbert-base-uncased-finetuned-sst-2-english` | Classifies text as Positive or Negative |
| ❓ Question Answering | `deepset/roberta-base-squad2` | Extracts an answer from a context paragraph |

---

## 🚀 How to Run Locally

### 1. Clone / Download the files
```
app.py
requirements.txt
README.md
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Set your Hugging Face token
Getting a free token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
gives you higher API rate limits.

**Windows (PowerShell):**
```powershell
$env:HF_TOKEN = "hf_your_token_here"
```

**macOS / Linux:**
```bash
export HF_TOKEN="hf_your_token_here"
```

### 4. Launch the app
```bash
python app.py
```
Open the URL printed in the terminal (e.g. `http://127.0.0.1:7860`).

---

## ☁️ Deploy on Hugging Face Spaces (Free)

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. Choose **Gradio** as the SDK
3. Upload `app.py`, `requirements.txt`, and `README.md`
4. In **Settings → Repository secrets**, add `HF_TOKEN` with your token value
5. The Space builds automatically — you'll get a public URL in ~1-2 minutes!

---

## 📁 Project Structure

```
Hugging Face/
├── app.py            ← Main Gradio application
├── requirements.txt  ← Python dependencies
└── README.md         ← This file (also the Space config)
```

---

## 🛠️ Tech Stack

- **[Gradio](https://gradio.app)** — UI framework
- **[Hugging Face Hub](https://huggingface.co)** — Inference API + hosting
- **Models:** GPT-2, DistilBERT, RoBERTa (all open-source)

---

*Built as a beginner-friendly introduction to AI web apps.*
