import re
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline, TextIteratorStreamer
from threading import Thread

# -----------------------------
# Models
# -----------------------------

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

generator = pipeline(
    "text-generation",
    model="google/flan-t5-small"
)

documents = []
sources = []
index = None


# -----------------------------
# Semantic chunking
# -----------------------------

def chunk_text(text, chunk_size=500):

    sentences = re.split(r'(?<=[.!?]) +', text)

    chunks = []
    current_chunk = ""

    for sentence in sentences:

        if len(current_chunk) + len(sentence) < chunk_size:
            current_chunk += " " + sentence
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


# -----------------------------
# Build vector index
# -----------------------------

def build_index(text_chunks, file_sources):

    global documents, sources, index

    documents = text_chunks
    sources = file_sources

    embeddings = embedding_model.encode(text_chunks)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings).astype("float32"))


# -----------------------------
# Retrieval
# -----------------------------

def search(query, k=3):

    query_vector = embedding_model.encode([query])

    distances, indices = index.search(
        np.array(query_vector).astype("float32"),
        k
    )

    results = []

    for i in indices[0]:
        results.append({
            "text": documents[i],
            "source": sources[i]
        })

    return results


# -----------------------------
# Streaming answer generation
# -----------------------------

def generate_answer_stream(query):

    results = search(query)

    context = "\n".join([r["text"] for r in results])
    source_list = list(set([r["source"] for r in results]))

    prompt = f"""
You are a research assistant.

Answer ONLY using the provided context.
If the answer is not in the context say:
"I cannot find the answer in the provided documents."

Context:
{context}

Question:
{query}

Answer:
"""

    streamer = TextIteratorStreamer(
        generator.tokenizer,
        skip_prompt=True
    )

    generation_kwargs = dict(
        text_inputs=prompt,
        max_new_tokens=120,
        temperature=0.2,
        streamer=streamer
    )

    thread = Thread(target=generator, kwargs=generation_kwargs)
    thread.start()

    partial_text = ""

    for token in streamer:
        partial_text += token
        yield partial_text

    citations = "\n\nSources:\n" + "\n".join(source_list)

    yield partial_text + citations