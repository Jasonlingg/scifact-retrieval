import json
import os
import string

import nltk
from nltk.corpus import stopwords
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from beir.datasets.data_loader import GenericDataLoader

nltk.download("stopwords", quiet=True)
# common english words removed
STOP = set(stopwords.words("english"))


def tokenize(text):
    # remove special chars and capitalization
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return [t for t in text.split() if t not in STOP]

def main():
    # load everything
    corpus, queries, _ = GenericDataLoader(data_folder="datasets/scifact").load(split="test")

    doc_ids = list(corpus.keys())
    # tokenize  and put into a list of word lists
    tokenized_corpus = [tokenize(corpus[d]["title"] + " " + corpus[d]["text"]) for d in doc_ids]

    # expects the list of list format
    # compute term frequencies
    bm25 = BM25Okapi(tokenized_corpus)

    results = {}
    for qid, qtext in tqdm(queries.items()):
        scores = bm25.get_scores(tokenize(qtext))
        top_idx = scores.argsort()[::-1][:100]
        results[qid] = {doc_ids[i]: float(scores[i]) for i in top_idx}

    os.makedirs("results", exist_ok=True)
    with open("results/sparse_results.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
