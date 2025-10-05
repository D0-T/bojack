# rag_llama_local.py
import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import ollama

# ---------- CONFIG ----------
PDF_PATH = "chimera.pdf"
MODEL_EMBED = "sentence-transformers/all-MiniLM-L6-v2"  # small, fast
CHUNK_SIZE = 800   # chars, tweak
EMB_DIM = 384      # all-MiniLM-L6-v2 embedding dim
TOP_K = 4
OLLAMA_MODEL = "llama3:8b"   # make sure you've pulled this with `ollama pull llama3.1`
# ----------------------------

# 1) Load PDF and chunk
def load_and_chunk(pdf_path, chunk_size=CHUNK_SIZE):
    reader = PdfReader(pdf_path)
    text = ""
    for p in reader.pages:
        page_text = p.extract_text()
        if page_text:
            text += page_text + "\n"
    chunks = [ text[i:i+chunk_size] for i in range(0, len(text), chunk_size) ]
    chunks = [c.strip() for c in chunks if c.strip()]
    return chunks

# 2) Embed chunks
def embed_chunks(chunks, embed_model):
    embeddings = embed_model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings  # numpy array (n_chunks, dim)

# 3) Build FAISS index
def build_faiss_index(embeddings, dim):
    index = faiss.IndexFlatIP(dim)  # cosine similarity (since normalized)
    index.add(embeddings.astype(np.float32))
    return index

# 4) Query: embed query, search index, return text context
def retrieve(query, embed_model, index, chunks, top_k=TOP_K):
    q_emb = embed_model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    D, I = index.search(q_emb, top_k)
    results = [chunks[i] for i in I[0] if i < len(chunks)]
    return results, D[0].tolist()

# 5) Generate answer using Ollama
def generate_answer(context_chunks, query, model=OLLAMA_MODEL):
    context = "\n\n---\n\n".join(context_chunks)
    prompt = (
        "Use ONLY the following context to answer the question. "
        "If the answer is not contained, say you don't know.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {query}\n\nAnswer:"
    )

    response = ollama.chat(model=model, messages=[
        {"role": "user", "content": prompt}
    ])
    return response['message']['content']

# ----------------- main -----------------
def main():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"{PDF_PATH} not found.")

    print("Loading PDF and chunking...")
    chunks = load_and_chunk(PDF_PATH)

    print("Loading embedding model...")
    embed_model = SentenceTransformer(MODEL_EMBED)

    print(f"Embedding {len(chunks)} chunks...")
    embeddings = embed_chunks(chunks, embed_model)

    print("Building FAISS index...")
    index = build_faiss_index(embeddings, EMB_DIM)

    while True:
        q = input("\nAsk a question (or 'exit'): ").strip()
        if q.lower() in ("exit", "quit"):
            break
        contexts, scores = retrieve(q, embed_model, index, chunks, top_k=TOP_K)
        print("\nRetrieved contexts (scores):")
        for i, (c, s) in enumerate(zip(contexts, scores)):
            snippet = c[:400].replace("\n", " ")
            print(f"--- Context {i+1} (score {s:.4f}) ---\n{snippet}...\n")
        print("Generating answer with Ollama...")
        ans = generate_answer(contexts, q)
        print("\n=== ANSWER ===\n")
        print(ans)
        print("\n==============\n")

if __name__ == "__main__":
    main()
