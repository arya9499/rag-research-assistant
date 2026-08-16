import gradio as gr

from ingest import extract_text
from rag import chunk_text, build_index, add_to_index, generate_answer_stream

# ---------------------------------------------------
# Default Knowledge Base
# ---------------------------------------------------

DEFAULT_DOCS = {
    "bert_paper": """
BERT (Bidirectional Encoder Representations from Transformers) is a language
model introduced by Google in 2018. It solves the problem that earlier language
models could only read text in one direction at a time, which limited how well
they understood context. BERT is pre-trained with a masked language modelling
objective, randomly hiding tokens and learning to predict them from both the
left and right context simultaneously, plus a next-sentence prediction task.
The resulting representations can be fine-tuned with a single additional output
layer to reach strong results on question answering, named entity recognition
and sentence classification without task-specific architecture changes.
""",
    "transformer_paper": """
The Transformer architecture, introduced in 'Attention Is All You Need' in 2017,
replaces recurrence and convolution entirely with self-attention mechanisms.
Because every position attends to every other position directly, the model can
process an entire sequence in parallel rather than step by step, which makes
training dramatically faster than RNNs and LSTMs. The architecture consists of
an encoder stack and a decoder stack, each built from multi-head self-attention
layers and position-wise feed-forward networks, with positional encodings added
to the inputs so the model retains information about token order.
""",
    "gpt_paper": """
GPT (Generative Pre-trained Transformer) is a decoder-only language model
architecture that generates text by repeatedly predicting the next token in a
sequence. It is trained on large amounts of unlabelled text with a standard
autoregressive language modelling objective, then adapted to downstream tasks
through fine-tuning or prompting. Unlike BERT, GPT reads text left to right,
which makes it naturally suited to open-ended text generation.
""",
    "rag_paper": """
Retrieval Augmented Generation (RAG) combines document retrieval with language
model generation to produce grounded answers. Rather than relying solely on
knowledge stored in the model weights, a RAG system first embeds a user query
into a vector, searches a document index for the most semantically similar
passages, and then passes those passages to the language model as context. This
reduces hallucination, allows the knowledge base to be updated without
retraining the model, and makes answers traceable back to source documents.
""",
}


# ---------------------------------------------------
# Load Default Knowledge Base
# ---------------------------------------------------

def load_default_database():
    all_chunks = []
    all_sources = []

    for name, text in DEFAULT_DOCS.items():
        for chunk in chunk_text(text):
            all_chunks.append(chunk)
            all_sources.append(name)

    build_index(all_chunks, all_sources)


load_default_database()


# ---------------------------------------------------
# Process Uploaded PDFs
# ---------------------------------------------------

def load_pdfs(files):
    if not files:
        return "No files uploaded."

    all_chunks = []
    all_sources = []

    for file in files:
        path = getattr(file, "name", file)

        try:
            text = extract_text(path)
        except Exception as exc:  # noqa: BLE001
            return f"❌ Could not read {path.split('/')[-1]}: {exc}"

        filename = path.split("/")[-1]

        for chunk in chunk_text(text):
            all_chunks.append(chunk)
            all_sources.append(filename)

    if not all_chunks:
        return "❌ No extractable text found. Is the PDF a scanned image?"

    # add_to_index, NOT build_index -- build_index would wipe the built-in
    # knowledge base and every previously uploaded paper.
    add_to_index(all_chunks, all_sources)

    return f"✅ {len(files)} document(s) processed — {len(all_chunks)} chunks added."


def reset_database():
    load_default_database()
    return "♻️ Knowledge base reset to the built-in documents."


# ---------------------------------------------------
# Chat Function
# ---------------------------------------------------

def chat(message, history):
    history = list(history or [])

    if not message or not message.strip():
        yield history
        return

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})

    for partial in generate_answer_stream(message):
        history[-1]["content"] = partial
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
        "💡 Try questions like: **What problem does BERT solve?**, "
        "**Explain transformers**, or upload your own papers."
    )

    with gr.Row():

        with gr.Column(scale=1):
            gr.Markdown("### 📂 Upload Research Papers")

            pdf_files = gr.File(
                file_count="multiple",
                file_types=[".pdf"],
                label="Upload PDFs",
            )

            upload_btn = gr.Button("Process Documents")
            reset_btn = gr.Button("Reset Knowledge Base")

            upload_status = gr.Textbox(label="Status", interactive=False)

            upload_btn.click(load_pdfs, inputs=pdf_files, outputs=upload_status)
            reset_btn.click(reset_database, inputs=None, outputs=upload_status)

        with gr.Column(scale=2):
            gr.Markdown("### 💬 Chat")

            chatbot = gr.Chatbot(height=520, type="messages")

            msg = gr.Textbox(placeholder="Ask something about AI papers...")

            msg.submit(chat, inputs=[msg, chatbot], outputs=chatbot).then(
                lambda: "", None, msg
            )


demo.queue()
demo.launch(server_name="0.0.0.0")
