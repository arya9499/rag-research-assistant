import os
import re
from threading import Thread

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------
# Config
# ---------------------------------------------------

EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Local fallback generator. flan-t5-base is ~250M params and runs on free CPU.
# flan-t5-small (80M) is too weak for RAG -- it classifies instead of answering.
LOCAL_LLM = os.environ.get("LOCAL_LLM", "google/flan-t5-base")

# If HF_TOKEN is set in the Space secrets, answers come from a real instruct
# model over the Inference API instead. This is a night-and-day quality jump.
HOSTED_LLM = os.environ.get("HOSTED_LLM", "Qwen/Qwen2.5-7B-Instruct")
HF_TOKEN = os.environ.get("HF_TOKEN")

TOP_K = int(os.environ.get("TOP_K", "4"))
# Cosine-similarity floor. Chunks below this are treated as irrelevant, which
# is what lets the "I cannot find the answer" path actually fire.
MIN_SCORE = float(os.environ.get("MIN_SCORE", "0.25"))

NO_ANSWER = "I cannot find the answer in the provided documents."


# ---------------------------------------------------
# Embeddings + index state
# ---------------------------------------------------

embedding_model = SentenceTransformer(EMBED_MODEL)
_DIM = embedding_model.get_sentence_embedding_dimension()

documents = []
sources = []
index = None


def _new_index():
    # Inner product over L2-normalised vectors == cosine similarity, which is
    # what all-MiniLM-L6-v2 was actually trained for. Raw IndexFlatL2 over
    # un-normalised embeddings measurably degrades retrieval.
    return faiss.IndexFlatIP(_DIM)


def _embed(texts):
    vectors = embedding_model.encode(
        list(texts),
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(vectors, dtype="float32")


# ---------------------------------------------------
# Chunking
# ---------------------------------------------------

def chunk_text(text, chunk_size=900, overlap=150):
    """Split text into overlapping, sentence-aligned chunks."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?]) +", text)

    chunks = []
    current = ""

    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > chunk_size:
            chunks.append(current.strip())
            # Carry a tail of the previous chunk so facts spanning a boundary
            # are still retrievable.
            current = (current[-overlap:] + " " + sentence).strip() if overlap else sentence
        else:
            current = f"{current} {sentence}".strip()

    if current.strip():
        chunks.append(current.strip())

    return chunks


# ---------------------------------------------------
# Index construction
# ---------------------------------------------------

def build_index(text_chunks, file_sources):
    """Replace the entire index. Used once at startup."""
    global documents, sources, index

    documents = list(text_chunks)
    sources = list(file_sources)
    index = _new_index()

    if documents:
        index.add(_embed(documents))


def add_to_index(text_chunks, file_sources):
    """Append to the existing index, preserving what is already there."""
    global documents, sources, index

    text_chunks = list(text_chunks)
    file_sources = list(file_sources)

    if index is None:
        build_index(text_chunks, file_sources)
        return

    if not text_chunks:
        return

    documents.extend(text_chunks)
    sources.extend(file_sources)
    index.add(_embed(text_chunks))


# ---------------------------------------------------
# Retrieval
# ---------------------------------------------------

def search(query, k=TOP_K):
    if index is None or index.ntotal == 0:
        return []

    scores, ids = index.search(_embed([query]), min(k, index.ntotal))

    results = []
    for score, i in zip(scores[0], ids[0]):
        if i < 0 or score < MIN_SCORE:
            continue
        results.append(
            {"text": documents[i], "source": sources[i], "score": float(score)}
        )

    return results


# ---------------------------------------------------
# Generation backends
# ---------------------------------------------------

_client = None
if HF_TOKEN:
    from huggingface_hub import InferenceClient

    _client = InferenceClient(model=HOSTED_LLM, token=HF_TOKEN)

_generator = None


def _get_generator():
    """Lazily load the local model so startup is not blocked by the download."""
    global _generator
    if _generator is None:
        from transformers import pipeline

        # flan-t5 is an encoder-decoder model. It MUST be loaded as
        # "text2text-generation" -- "text-generation" mis-drives it and is the
        # single biggest cause of the garbage output.
        _generator = pipeline("text2text-generation", model=LOCAL_LLM)
    return _generator


def _build_prompt(context, query):
    return (
        "Answer the question using only the context below. "
        f'If the context does not contain the answer, reply exactly: "{NO_ANSWER}"\n\n'
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )


def generate_answer_stream(query):
    results = search(query)

    if not results:
        yield NO_ANSWER
        return

    context = "\n\n".join(f"[{r['source']}] {r['text']}" for r in results)
    prompt = _build_prompt(context, query)

    seen = set()
    source_list = []
    for r in results:
        if r["source"] not in seen:
            seen.add(r["source"])
            source_list.append(r["source"])

    partial = ""

    if _client is not None:
        for chunk in _client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=400,
            temperature=0.2,
            stream=True,
        ):
            delta = chunk.choices[0].delta.content or ""
            if delta:
                partial += delta
                yield partial
    else:
        from transformers import TextIteratorStreamer

        generator = _get_generator()

        # skip_special_tokens=True is what removes the trailing "</s>".
        # skip_prompt is deliberately NOT set: for encoder-decoder models the
        # streamer only ever sees decoder tokens, so skipping would eat the
        # first real chunk of the answer.
        streamer = TextIteratorStreamer(
            generator.tokenizer,
            skip_special_tokens=True,
        )

        generation_kwargs = dict(
            text_inputs=prompt,
            max_new_tokens=256,
            do_sample=False,  # temperature is silently ignored without this
            streamer=streamer,
        )

        thread = Thread(target=generator, kwargs=generation_kwargs, daemon=True)
        thread.start()

        for token in streamer:
            partial += token
            yield partial

        thread.join()

    partial = partial.strip() or NO_ANSWER

    if partial.strip() == NO_ANSWER:
        yield partial
        return

    yield partial + "\n\nSources:\n" + "\n".join(f"- {s}" for s in source_list)
