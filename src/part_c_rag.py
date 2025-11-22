import os
import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ------------------------------------------------------------------
# BASIC CLEANER
# ------------------------------------------------------------------
def tidy(text):
    text = text.replace("\n", " ")
    text = " ".join(text.split())
    return text.strip()


# ------------------------------------------------------------------
# LOAD MODELS
# ------------------------------------------------------------------
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
gen_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")


# ------------------------------------------------------------------
# LOAD KB FILES
# ------------------------------------------------------------------
def load_kb(folder="data/kb"):
    kb_list = []
    for fname in os.listdir(folder):
        if fname.endswith(".txt"):
            path = os.path.join(folder, fname)
            text = tidy(open(path, "r", encoding="utf-8").read())
            kb_list.append({"file": fname, "content": text})
    return kb_list


# ------------------------------------------------------------------
# EMBED ALL DOCUMENTS
# ------------------------------------------------------------------
def embed_kb(docs):
    embeddings = []
    for doc in docs:
        emb = encoder.encode(doc["content"], convert_to_numpy=True)
        embeddings.append(emb / (np.linalg.norm(emb) + 1e-9))
    return np.vstack(embeddings)


# ------------------------------------------------------------------
# RETRIEVAL USING COSINE SIMILARITY
# ------------------------------------------------------------------
def fetch_top_docs(query, kb_docs, kb_embeddings, top_k=3):
    q = tidy(query)
    q_emb = encoder.encode(q, convert_to_numpy=True)
    q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-9)

    sims = kb_embeddings @ q_emb.T

    idx_sorted = np.argsort(sims)[::-1][:top_k]

    result = []
    for idx in idx_sorted:
        result.append({
            "file": kb_docs[idx]["file"],
            "content": kb_docs[idx]["content"][:250] + "...",
            "similarity": float(sims[idx])
        })
    return result


# ------------------------------------------------------------------
# GENERATION (FLAN-T5)
# ------------------------------------------------------------------
def build_answer(query, retrieved_docs):
    combined = "\n\n".join([f"{d['file']}:\n{d['content']}" for d in retrieved_docs])

    prompt = f"""
You are a Hiver support specialist. Answer using ONLY the information from the context.
Do not invent steps that are not present. Provide a short, clear explanation.

CONTEXT:
{combined}

QUESTION: {query}

FINAL ANSWER:
"""

    batch = tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
    out = gen_model.generate(
        **batch,
        max_new_tokens=180,
        num_beams=5,
        no_repeat_ngram_size=4,
        early_stopping=True
    )
    return tok.decode(out[0], skip_special_tokens=True).strip()


# ------------------------------------------------------------------
# FULL PIPELINE FOR ONE QUERY
# ------------------------------------------------------------------
def process(query, kb_docs, kb_embeddings):
    retrieved = fetch_top_docs(query, kb_docs, kb_embeddings, top_k=3)
    answer = build_answer(query, retrieved)

    conf = round(sum([d["similarity"] for d in retrieved]) / len(retrieved), 3)

    return {
        "query": query,
        "retrieved_documents": [
            {"file": d["file"], "similarity": round(d["similarity"], 3)}
            for d in retrieved
        ],
        "generated_answer": answer,
        "confidence": conf
    }


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
if __name__ == "__main__":
    print("\n🔄 Loading KB Articles...")
    kb_docs = load_kb("data/kb")
    kb_embeddings = embed_kb(kb_docs)

    QUERIES = [
        "How do I configure automations in Hiver?",
        "Why is CSAT not appearing?"
    ]

    results = []

    print("\n⚡ Running RAG queries...\n")
    for q in QUERIES:
        res = process(q, kb_docs, kb_embeddings)
        results.append(res)

        print("Query:", q)
        print("Top Doc:", res["retrieved_documents"][0]["file"])
        print("Confidence:", res["confidence"])
        print("Answer:", res["generated_answer"])
        print("-" * 80)

    with open("part_c_results_bhavya.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n✔ Part C Completed → part_c_results_bhavya.json saved\n")
