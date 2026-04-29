import json
import os

import faiss
from sentence_transformers import SentenceTransformer

from beir.datasets.data_loader import GenericDataLoader


def main():
    corpus, queries, _ = GenericDataLoader(data_folder="datasets/scifact").load(split="test")

    # use all-MiniLM-L6-v2 its small and quick
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # encode corpus with all text in 384 dims 
    doc_ids = list(corpus.keys())
    doc_texts = [corpus[d]["title"] + ". " + corpus[d]["text"] for d in doc_ids]
    doc_embs = model.encode(doc_texts, batch_size=64, show_progress_bar=True,
                            normalize_embeddings=True).astype("float32")

    index = faiss.IndexFlatIP(doc_embs.shape[1])
    index.add(doc_embs)

    # now encode the quries into embeddings
    qids = list(queries.keys())
    qtexts = [queries[qid] for qid in qids]
    q_embs = model.encode(qtexts, batch_size=64, show_progress_bar=True,
                          normalize_embeddings=True).astype("float32")

    # FAISS finces 100 closest docs
    scores, indices = index.search(q_embs, 100)

    results = {}
    for row, qid in enumerate(qids):
        results[qid] = {doc_ids[indices[row, col]]: float(scores[row, col]) for col in range(100)}

    os.makedirs("results", exist_ok=True)
    with open("results/dense_results.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
