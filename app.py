import gradio as gr
from ingest import extract_text
from rag import chunk_text, build_index, generate_answer_stream
# ---------------------------------------------------
# Default Knowledge Base
# ---------------------------------------------------

DEFAULT_DOCS = {
    "bert_paper": """
BERT (Bidirectional Encoder Representations from Transformers) is a language
model introduced by Google in 2018 that learns bidirectional context using the
Transformer architecture.
""",

    "transformer_paper": """
The Transformer architecture introduced in 'Attention Is All You Need'
replaces recurrence with self-attention mechanisms allowing parallel sequence processing.
""",

    "gpt_paper": """
GPT (Generative Pre-trained Transformer) is a language model architecture
that generates text by predicting the next token in a sequence.
""",

    "rag_paper": """
Retrieval Augmented Generation (RAG) combines document retrieval with
language models to generate grounded answers.
"""
}


# ---------------------------------------------------
# Load Default Knowledge Base
# ---------------------------------------------------

def load_default_database():

    all_chunks = []
    all_sources = []

    for name, text in DEFAULT_DOCS.items():

        chunks = chunk_text(text)

        for chunk in chunks:
            all_chunks.append(chunk)
            all_sources.append(name)

    build_index(all_chunks, all_sources)


load_default_database()


# ---------------------------------------------------
# Process Uploaded PDFs
# ---------------------------------------------------

def load_pdfs(files):

    if files is None:
        return "No files uploaded."

    all_chunks = []
    all_sources = []

    for file in files:

        text = extract_text(file.name)

        chunks = chunk_text(text)

        filename = file.name.split("/")[-1]

        for chunk in chunks:
            all_chunks.append(chunk)
            all_sources.append(filename)

    build_index(all_chunks, all_sources)

    return f"✅ {len(files)} document(s) processed successfully."


# ---------------------------------------------------
# Chat Function
# ---------------------------------------------------

def chat(message, history):

    if history is None:
        history = []

    history.append({
        "role": "user",
        "content": message
    })

    response_text = ""

    for token in generate_answer_stream(message):

        response_text = token

        if len(history) > 0 and history[-1]["role"] == "assistant":
            history[-1]["content"] = response_text
        else:
            history.append({
                "role": "assistant",
                "content": response_text
            })

        yield history


# ---------------------------------------------------
# UI Styling
# ---------------------------------------------------

custom_css = """
body {
    background: linear-gradient(135deg,#eef2ff,#f0fdf4);
}

#title {
    text-align:center;
    font-size:36px;
    font-weight:bold;
    background: linear-gradient(90deg,#6366f1,#22c55e);
    -webkit-background-clip: text;
    color: transparent;
}

#subtitle {
    text-align:center;
    color:#475569;
}

.gr-button {
    background: linear-gradient(90deg,#6366f1,#22c55e);
    color:white;
}

.gr-chatbot {
    border-radius:12px;
}
"""


# ---------------------------------------------------
# UI Layout
# ---------------------------------------------------

with gr.Blocks(css=custom_css) as demo:

    gr.Markdown("<div id='title'>📄 RAG Research Assistant</div>")
    gr.Markdown("<div id='subtitle'>Upload research papers or ask questions directly</div>")

    gr.Markdown(
        "💡 Try questions like: **What is BERT?**, **Explain transformers**, or upload your own papers."
    )

    with gr.Row():

        # Sidebar
        with gr.Column(scale=1):

            gr.Markdown("### 📂 Upload Research Papers")

            pdf_files = gr.File(
                file_count="multiple",
                file_types=[".pdf"],
                label="Upload PDFs"
            )

            upload_btn = gr.Button("Process Documents")

            upload_status = gr.Textbox(
                label="Status",
                interactive=False
            )

            upload_btn.click(
                load_pdfs,
                inputs=pdf_files,
                outputs=upload_status
            )

        # Chat area
        with gr.Column(scale=2):

            gr.Markdown("### 💬 Chat")

            chatbot = gr.Chatbot(height=520)

            msg = gr.Textbox(
                placeholder="Ask something about AI papers..."
            )

            msg.submit(
                chat,
                inputs=[msg, chatbot],
                outputs=chatbot
            ).then(
                lambda: "",
                None,
                msg
            )


demo.queue()
demo.launch(server_name="0.0.0.0")