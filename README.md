# SciFact Retrieval: BM25 vs Dense

This project implements and compares two retrieval methods on the **SciFact** dataset from the [BEIR benchmark](https://github.com/beir-cellar/beir):

- A **sparse retriever** built on BM25 via `rank-bm25`.
- A **dense retriever** built on `sentence-transformers/all-MiniLM-L6-v2` with a FAISS index.

Both retrievers produce top-100 results per query in the standardized JSON format expected by `evaluation.py`, and both can be evaluated with the same script for an apples-to-apples comparison.

---

## Project Structure

```
scifact-retrieval/
├── README.md
├── requirements.txt          # pip dependencies
├── run_all.sh                # one-shot script: download + both retrievers + eval
│
├── download_data.py          # fetches the SciFact dataset from BEIR
├── sparse_retrieval.py       # BM25 retriever → results/sparse_results.json
├── dense_retrieval.py        # MiniLM + FAISS retriever → results/dense_results.json
├── evaluation.py             # runs BEIR's evaluator on a results file
│
├── datasets/
│   └── scifact/              # corpus.jsonl, queries.jsonl, qrels/ (created by download_data.py)
│
└── results/
    ├── sparse_results.json   # {qid: {doc_id: score, ...}} top-100 from BM25
    └── dense_results.json    # {qid: {doc_id: score, ...}} top-100 from MiniLM
```

---

## Setup

```bash
# 1. (Recommended) create a virtual environment.
python -m venv .venv
source .venv/bin/activate

# 2. Install dependencies.
pip install -r requirements.txt
```

---

## How to run

### Step by step

```bash
# 1. Download the dataset (~5K docs, ~2 MB).
python download_data.py

# 2. Run BM25 (fast — under a minute on CPU).
python sparse_retrieval.py

# 3. Run dense retrieval (a few minutes; the corpus encoding step dominates).
python dense_retrieval.py

# 4. Evaluate.
python evaluation.py datasets/scifact results/sparse_results.json
python evaluation.py datasets/scifact results/dense_results.json
```

---

## Implementation Notes

A few design choices worth flagging:

- **Document representation.** Each SciFact document has a `title` and a `text` field. Both retrievers concatenate `title + " " + text` before tokenization/encoding, so the comparison is fair and both methods see the same input signal.
- **Sparse tokenization.** Lowercase → strip punctuation → whitespace split → drop NLTK English stopwords and length-1 tokens.
- **Sparse index.** `BM25Okapi` from `rank-bm25` with default `k1=1.5, b=0.75`.
- **Dense model.** `all-MiniLM-L6-v2` — 384-dim embeddings, ~80 MB download, fast on CPU
- **Dense index.** `faiss.IndexFlatIP` — inner-product search.
- **Top-K = 100** for both retrievers, matching what `evaluation.py` expects for Recall@100.

---

## Results

Measured on the SciFact test split (300 queries, 5,183 documents) using `evaluation.py`:

| Retriever | NDCG@10 | NDCG@100 | MAP@10 | Recall@10 | Recall@100 |
|---|---|---|---|---|---|
| BM25 (sparse) | 0.6485 | 0.6715 | 0.6038 | 0.7728 | 0.8709 |
| MiniLM + FAISS (dense) | 0.6484 | 0.6783 | 0.5990 | 0.7883 | **0.9250** |

### Discussion: which retriever performed better, and why?

**The two methods are essentially tied at NDCG@10 (0.6485 vs 0.6484), but the dense retriever pulls clearly ahead on Recall@100 (0.925 vs 0.871, a ~5.4 point gap).** This means both methods are about equally good at putting *one* relevant abstract near the top, but the dense model is better at making sure relevant abstracts appear *somewhere* in the top 100.

A few observations on why this pattern shows up on SciFact:

- SciFact queries are scientific *claims* (e.g., "BRCA1 mutations cause breast cancer"). They share heavy lexical overlap with domain-specific terms, gene names, and named entities that BM25 can match exactly. This plays directly to BM25's strengths and explains why it stays competitive at NDCG@10 despite using no learned representation.
- The dense retriever's Recall@100 advantage suggests it is picking up semantically related abstracts that share concepts but not exact terminology like paraphrases, synonyms that BM25 cannot match.
- However, the dense model's *ranking quality within the top 10* is no better than BM25's, despite having access to more relevant documents in its candidate set. This is consistent with the BEIR paper's finding that out-of-domain dense retrievers often underperform BM25 on top-ranked precision in scientific text. Note that MiniLM was trained on web data noot biomedical data.
- Recall@10 also favors the dense retriever (0.788 vs 0.773), though by a smaller margin.

### Trade-offs observed

| Dimension | BM25 | MiniLM + FAISS |
|---|---|---|
| Indexing time | < 1 second | ~30 seconds (CPU) / ~3 seconds|
| Index memory | small inverted index | ~8 MB for 5K × 384 float32 vectors |
| Training data | none required | required (pre-trained model handles this) |
| Out-of-domain robustness | strong | weaker on scientific text |

### Practical takeaway

For a real-world fact-checking system over scientific literature, neither method is sufficient on its own. 

The hybrid setup of a RAG would recover the precision benefits of BM25 on exact-match terms (gene names, drug names, technical jargon) while still capturing the semantic-paraphrase benefits of dense retrieval. It is the standard production pattern in modern systems for this reason.

