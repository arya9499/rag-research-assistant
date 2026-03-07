---
title: RAG Research Assistant
emoji: 📄
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: "6.8.0"
app_file: app.py
pinned: false
---

# 📄 RAG Research Assistant

This project implements a Retrieval-Augmented Generation (RAG) system that can answer questions from research papers.

## Features

- Upload and process multiple PDF research papers
- Default AI knowledge base when no files are uploaded
- Semantic text chunking
- Vector search using FAISS
- LLM-based answer generation
- Streaming responses
- Interactive UI using Gradio

## Tech Stack

- Python
- Gradio
- SentenceTransformers
- FAISS
- Hugging Face Transformers

## Example Questions

- What problem does BERT solve?
- Explain the Transformer architecture.
- What is Retrieval-Augmented Generation?

## Local Setup

Clone the repository:

git clone https://github.com/YOUR_USERNAME/rag-research-assistant.git

Install dependencies:

pip install -r requirements.txt

Run the app:

python app.py

Open:

http://127.0.0.1:7860

## Live Demo
(After deployment)

https://huggingface.co/spaces/arya9499/rag-research-assistant
