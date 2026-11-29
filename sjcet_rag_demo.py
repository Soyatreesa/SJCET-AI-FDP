"""
sjcet_rag_demo.py — RAG demo over SJCET Palai homepage

Run locally:
    pip install requests beautifulsoup4 gradio sentence-transformers transformers torch
    python sjcet_rag_demo.py

On Colab:
    !pip install -q requests beautifulsoup4 gradio sentence-transformers transformers
    !python sjcet_rag_demo.py   # prints a *.gradio.live URL

What it does:
1. Crawls https://sjcetpalai.ac.in/ and splits the homepage by H2/H3 headings.
2. Builds a TF-IDF index from the section chunks.
3. Optionally loads MiniLM embeddings for dense retrieval.
4. Optionally loads Qwen2.5-0.5B-Instruct for generation.
5. Launches a Gradio app with three tabs: Ask, How this app works, Documents.
"""

import re
import time
import numpy as np
import requests
from bs4 import BeautifulSoup

# ----------------------------------------------------------------------------
# 1. Crawl SJCET homepage and split by section headings
# ----------------------------------------------------------------------------
SJCET_URL = "https://sjcetpalai.ac.in/"
CACHE_FILE = "sjcet_homepage.html"

def fetch_homepage(use_cache=True):
    """Download SJCET homepage, or load from local cache."""
    import os
    if use_cache and os.path.exists(CACHE_FILE):
        print(f"[crawl] Using cached {CACHE_FILE}")
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return f.read()
    print(f"[crawl] Fetching {SJCET_URL} ...")
    headers = {"User-Agent": "Mozilla/5.0 (RAG teaching demo; contact: lab@example.edu)"}
    resp = requests.get(SJCET_URL, headers=headers, timeout=20)
    resp.raise_for_status()
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        f.write(resp.text)
    time.sleep(1)  # be polite
    return resp.text


def split_by_headings(html):
    """
    Split page content at H2/H3 boundaries.
    Each chunk = heading + all text until the next H2/H3.
    Drops nav/footer/script/style noise.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Remove obvious noise
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    chunks = []
    current_heading = None
    current_text = []

    def flush():
        if current_heading and current_text:
            body = " ".join(current_text).strip()
            body = re.sub(r"\s+", " ", body)
            if len(body.split()) > 15:  # ignore near-empty sections
                chunks.append(f"{current_heading}. {body}")

    # Walk all text-bearing elements in document order
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        text = el.get_text(strip=True)
        if not text:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            flush()
            current_heading = text.rstrip(".")
            current_text = []
        elif el.name == "p":
            current_text.append(text)
        elif el.name == "li":
            # keep list items only if short and informative
            if len(text.split()) < 40:
                current_text.append(text)

    flush()

    # Fallback: if heading-split yields < 5 chunks, fall back to word windows
    if len(chunks) < 5:
        print(f"[crawl] Heading-split produced only {len(chunks)} chunks; falling back to word windows.")
        full_text = soup.get_text(" ", strip=True)
        full_text = re.sub(r"\s+", " ", full_text)
        words = full_text.split()
        chunks = [" ".join(words[i:i+120]) for i in range(0, len(words), 100)]

    print(f"[crawl] Produced {len(chunks)} chunks (avg {int(np.mean([len(c.split()) for c in chunks]))} words)")
    return chunks


# ----------------------------------------------------------------------------
# 2. TF-IDF from scratch
# ----------------------------------------------------------------------------
_tokenize = lambda text: re.findall(r"(?u)\b\w\w+\b", text.lower())

def _tf_matrix(texts, vocab, w2i):
    M = np.zeros((len(texts), len(vocab)))
    for r, t in enumerate(texts):
        for w in _tokenize(t):
            if w in w2i:
                M[r, w2i[w]] += 1
    return M

def build_tfidf(chunks):
    vocab = sorted({w for c in chunks for w in _tokenize(c)})
    w2i = {w: i for i, w in enumerate(vocab)}
    N = len(chunks)
    df = (_tf_matrix(chunks, vocab, w2i) > 0).sum(0)
    idf = np.log((1 + N) / (1 + df)) + 1

    def tfidf(texts):
        M = _tf_matrix(texts, vocab, w2i) * idf
        return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)

    return tfidf, tfidf(chunks)


# ----------------------------------------------------------------------------
# 3. Build index + optional dense embeddings
# ----------------------------------------------------------------------------
CHUNKS = split_by_headings(fetch_homepage())
TFIDF_FN, D_TFIDF = build_tfidf(CHUNKS)

EMBEDDER = None
E_DENSE = None
try:
    from sentence_transformers import SentenceTransformer
    EMBEDDER = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    E_DENSE = EMBEDDER.encode(CHUNKS, normalize_embeddings=True)
    print("[init] Dense embedder loaded.")
except Exception as e:
    print(f"[init] Dense embedder unavailable ({type(e).__name__}). TF-IDF only.")


def search_tfidf(query, k=3):
    scores = D_TFIDF @ TFIDF_FN([query])[0]
    top = np.argsort(-scores)[:k]
    return top.tolist(), scores[top]


def search_dense(query, k=3):
    if EMBEDDER is None:
        return search_tfidf(query, k)
    qv = EMBEDDER.encode([query], normalize_embeddings=True)[0]
    scores = E_DENSE @ qv
    top = np.argsort(-scores)[:k]
    return top.tolist(), scores[top]


def retriever_name():
    return "Dense (MiniLM)" if EMBEDDER is not None else "TF-IDF"


# ----------------------------------------------------------------------------
# 4. Optional language model
# ----------------------------------------------------------------------------
LM = None
TOK = None
DEVICE = "cpu"
LM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    TOK = AutoTokenizer.from_pretrained(LM_NAME)
    LM = AutoModelForCausalLM.from_pretrained(LM_NAME).to(DEVICE).eval()
    print(f"[init] LM loaded: {LM_NAME} on {DEVICE}.")
except Exception as e:
    print(f"[init] LM unavailable ({type(e).__name__}). Answers will be placeholder text.")


def chat(messages, max_new_tokens=200):
    if LM is None:
        return "[No language model loaded — install transformers + torch and re-run.]"
    import torch
    text = TOK.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = TOK(text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = LM.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return TOK.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


SYSTEM = (
    "You answer questions about St. Joseph's College of Engineering and Technology (SJCET), Palai "
    "using ONLY the context provided from its homepage. "
    "If the context does not contain the answer, reply exactly: "
    "I don't know based on the provided documents."
)


def build_prompt(question, k=3):
    ids, _ = search_dense(question, k) if EMBEDDER is not None else search_tfidf(question, k)
    context = "\n\n".join(f"[{i}] {CHUNKS[i]}" for i in ids)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    return messages, ids


def rag_answer(question, k=3):
    msgs, ids = build_prompt(question, k)
    answer = chat(msgs)
    sources = "\n\n".join(
        f"**[{i}]** {CHUNKS[i][:200]}..." if len(CHUNKS[i]) > 200 else f"**[{i}]** {CHUNKS[i]}"
        for i in ids
    )
    return answer, ids, sources


# ----------------------------------------------------------------------------
# 5. Explanation panel
# ----------------------------------------------------------------------------
HOW_IT_WORKS = """
### How this app works

This app answers questions about **SJCET Palai** by retrieving relevant passages from the college homepage and asking a small language model to answer **using only those passages**.

| Step | What happens |
|---|---|
| **1. Crawl** | The homepage `https://sjcetpalai.ac.in/` is fetched and saved locally (`sjcet_homepage.html`). |
| **2. Split** | The page is cut at every `H2`/`H3` heading, so each chunk is one coherent section (Vision, MoU with IIT Bombay, NCC, etc.). |
| **3. Index** | Each chunk is converted to a vector. TF-IDF (word overlap) is always available. MiniLM (meaning-based) is used if installed. |
| **4. Retrieve** | Your question is vectorised the same way, and the top-`k` nearest chunks are selected. |
| **5. Generate** | The chunks are pasted into a prompt with a strict instruction: *answer only from this context*. |
| **6. Verify** | The retrieved chunks are shown alongside the answer, so you can check grounding. |

**Why this is a teaching demo, not a production system**

- Only **one page** is indexed. Questions about hostel rules, library timings, or fee structure will correctly return *"I don't know"* — those facts are not on the homepage.
- The model is **Qwen2.5-0.5B**, a small instruction-tuned LLM. It may occasionally ignore the context; a larger model follows instructions better.
- TF-IDF fails on paraphrases (*"abroad"* vs *"international"*). MiniLM handles them better.

**Try asking**

- *"Which companies has SJCET signed MoUs with?"* → should list IIT Bombay, Red Hat, Oracle, etc.
- *"What is the motto of NCC?"* → should quote *"Unity and Discipline."*
- *"When was the ASME chapter formed?"* → should say *"25th January, 2018."*
- *"What is the hostel curfew?"* → **correct answer: "I don't know based on the provided documents."** This is the key lesson: RAG cannot invent facts that are not in the index.
"""

# ----------------------------------------------------------------------------
# 6. Gradio app
# ----------------------------------------------------------------------------
def build_app():
    import gradio as gr

    def respond(question, k):
        if not question.strip():
            return "Please type a question.", "", ""
        answer, ids, sources = rag_answer(question, k=int(k))
        status = f"Retriever: **{retriever_name()}** · Retrieved chunk IDs: `{ids}`"
        return answer, sources, status

    with gr.Blocks(title="SJCET Palai RAG Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🎓 SJCET Palai — RAG Demo\n"
            "Ask about SJCET's homepage. The model answers **only** from indexed sections."
        )

        with gr.Tabs():
            with gr.Tab("Ask"):
                with gr.Row():
                    with gr.Column(scale=3):
                        question = gr.Textbox(label="Your question", lines=2,
                                              placeholder="e.g. Which companies has SJCET signed MoUs with?")
                        k_slider = gr.Slider(1, 5, value=3, step=1, label="Chunks to retrieve (k)")
                        ask_btn = gr.Button("Ask", variant="primary")
                    with gr.Column(scale=2):
                        status = gr.Markdown("Retriever: —")

                answer_box = gr.Textbox(label="🟢 Answer", lines=8, interactive=False)
                sources_box = gr.Markdown(label="🔵 Sources (chunks sent to the model)")

                ask_btn.click(respond, [question, k_slider], [answer_box, sources_box, status])
                question.submit(respond, [question, k_slider], [answer_box, sources_box, status])

                gr.Examples(
                    examples=[
                        ["Which companies has SJCET signed MoUs with?", 3],
                        ["What is the motto of NCC?", 3],
                        ["When was the ASME chapter formed?", 3],
                        ["What is the hostel curfew?", 3],
                        ["What is the vision of SJCET?", 3],
                    ],
                    inputs=[question, k_slider],
                )

            with gr.Tab("How this app works"):
                gr.Markdown(HOW_IT_WORKS)

            with gr.Tab("Indexed chunks"):
                preview = "\n\n".join(f"**[{i}]** {c[:300]}..." if len(c) > 300 else f"**[{i}]** {c}"
                                      for i, c in enumerate(CHUNKS))
                gr.Markdown(preview)

        gr.Markdown(
            f"---\n**Status:** retriever = `{retriever_name()}` · "
            f"LLM = `{LM_NAME if LM is not None else 'not loaded'}` · device = `{DEVICE}`"
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(share=True)