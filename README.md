---
title: RAG Research Assistant
emoji: 📄
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: "6.8.0"
python_version: "3.10"
app_file: app.py
pinned: false
---

# 📄 RAG Research Assistant

This project implements a Retrieval-Augmented Generation (RAG) system that answers questions from research papers.

## Features

- Upload and process multiple PDFs
- Built-in AI knowledge base
- Semantic chunking
- Vector search using FAISS
- LLM-powered answers
- Streaming responses
- Interactive UI using Gradio

## Example Questions

- What problem does BERT solve?
- Explain transformers.
- What is retrieval augmented generation?

## Run Locally

```bash
pip install -r requirements.txt
python app.py

Open:

http://127.0.0.1:7860

## Live Demo
(After deployment)

https://huggingface.co/spaces/arya9499/rag-research-assistant
