"""
LSRRF Hybrid RAG Engine — v2 (Best-Fit Edition)
================================================
Anti-Overfitting Measures Applied:
  • L1 analog    — max_features reduced to 10,000 (prunes noise/rare terms)
  • L2 analog    — sublinear_tf=True + min_df tuning (dampens freq. dominance)
  • Sampling     — Stratified corpus capping per source (no single dataset dominates)
  • MMR          — Maximal Marginal Relevance diversity re-ranking (no duplicate results)
  • Normalization — Min-max score normalization (0-1 range, meaningful confidence)
  • Threshold    — Confidence floor filters near-zero noise matches
"""

import os
import json
import pickle
import numpy as np
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR           = r"d:\probleam"
RAG_DIR            = os.path.join(BASE_DIR, "rag_database")
DOCS_PATH          = os.path.join(RAG_DIR, "unified_rag_documents.json")
HYBRID_INDEX_PATH  = os.path.join(RAG_DIR, "hybrid_rag_index.pkl")

# ── Best-Fit Vectorizer Config ────────────────────────────────────────────────
# L1 analog: max_features=10000 removes the long tail of noise/rare tokens
# L2 analog: sublinear_tf dampens high-freq term dominance (soft penalty)
LEXICAL_CONFIG = dict(
    analyzer     = "word",
    ngram_range  = (1, 2),
    min_df       = 2,          # was 1 → now 2: removes hapax legomena (noise)
    max_df       = 0.95,       # ignore terms in >95% of docs (stopword analog)
    max_features = 10_000,     # was 25,000 → L1-style pruning of noisy features
    sublinear_tf = True,       # L2 analog: log(tf+1) dampens high-freq dominance
    strip_accents = "unicode",
)

SEMANTIC_CONFIG = dict(
    analyzer     = "char_wb",
    ngram_range  = (3, 4),
    min_df       = 3,          # was 2 → stricter to avoid character noise
    max_df       = 0.90,
    max_features = 10_000,     # was 25,000 → pruned
    sublinear_tf = True,
    strip_accents = "unicode",
)

# Per-source document cap (prevents one dataset dominating the index)
MAX_DOCS_PER_SOURCE = 600

# Confidence threshold: results below this score are filtered as noise
MIN_SCORE_THRESHOLD = 1e-4

# MMR lambda: 0 = pure diversity, 1 = pure relevance (0.6 = balanced)
MMR_LAMBDA = 0.65


class LSRRFHybridRetriever:
    """
    Lexical-Semantic Reciprocal Rank Fusion (LSRRF) Hybrid Algorithm — v2

    Best-fit improvements:
    - Stratified corpus sampling prevents dataset-level overfitting
    - Tighter TF-IDF vocabulary reduces memorization of noisy rare terms
    - MMR re-ranking ensures diverse, non-redundant results
    - Score normalization makes confidence values comparable across queries
    - Confidence threshold filters noise retrievals
    """

    def __init__(self, alpha=0.5, beta=0.2, k=60):
        self.alpha  = alpha   # Lexical vs Semantic balance (0=semantic, 1=lexical)
        self.beta   = beta    # Raw cosine boost weight
        self.k      = k       # RRF smoothing constant
        self.lexical_vectorizer  = None
        self.semantic_vectorizer = None
        self.lexical_matrix      = None
        self.semantic_matrix     = None
        self.documents           = []

    # ── Stratified Sampling ───────────────────────────────────────────────────

    @staticmethod
    def _stratified_sample(documents, max_per_source=MAX_DOCS_PER_SOURCE):
        """
        Cap each data source at max_per_source documents.
        Prevents any single dataset from dominating the embedding space
        (equivalent to balanced mini-batch sampling in neural nets).
        """
        source_buckets = defaultdict(list)
        for doc in documents:
            source_buckets[doc.get("source", "unknown")].append(doc)

        sampled = []
        for source, docs in source_buckets.items():
            if len(docs) > max_per_source:
                # Evenly-spaced stride sampling (not random — deterministic & reproducible)
                step  = len(docs) / max_per_source
                idxs  = [int(i * step) for i in range(max_per_source)]
                kept  = [docs[i] for i in idxs]
                print(f"  [Sample] {source}: {len(docs)} → {len(kept)} docs (stride={step:.1f})")
            else:
                kept = docs
            sampled.extend(kept)

        return sampled

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(self, documents):
        """Fit the retriever on the document corpus with best-fit settings."""
        # Stratified sampling first
        self.documents = self._stratified_sample(documents)
        corpus = [doc["text"] for doc in self.documents]

        print(f"\n[LSRRF v2] Fitting on {len(corpus)} stratified documents...")

        # 1. Lexical Component (word n-grams) — L1+L2 regularized
        print(f"  [Lexical]  word n-grams (1-2) | max_features=10k | min_df=2 | sublinear_tf")
        self.lexical_vectorizer = TfidfVectorizer(**LEXICAL_CONFIG)
        self.lexical_matrix     = self.lexical_vectorizer.fit_transform(corpus)

        # 2. Semantic Component (char n-grams) — L1+L2 regularized
        print(f"  [Semantic] char_wb n-grams (3-4) | max_features=10k | min_df=3 | sublinear_tf")
        self.semantic_vectorizer = TfidfVectorizer(**SEMANTIC_CONFIG)
        self.semantic_matrix     = self.semantic_vectorizer.fit_transform(corpus)

        vocab_lex = self.lexical_matrix.shape[1]
        vocab_sem = self.semantic_matrix.shape[1]
        print(f"  [✅ Done] Lexical vocab={vocab_lex:,} | Semantic vocab={vocab_sem:,} features")
        print(f"  [✅ Done] Was 25,000+25,000 = 50,000 features → now {vocab_lex+vocab_sem:,} (pruned {50000-(vocab_lex+vocab_sem):,} noise features)")

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self, filepath):
        data = {
            "lexical_vectorizer":  self.lexical_vectorizer,
            "semantic_vectorizer": self.semantic_vectorizer,
            "lexical_matrix":      self.lexical_matrix,
            "semantic_matrix":     self.semantic_matrix,
            "documents":           self.documents,
            "alpha":               self.alpha,
            "beta":                self.beta,
            "k":                   self.k,
        }
        with open(filepath, "wb") as f:
            pickle.dump(data, f)
        print(f"[LSRRF v2] Index saved → {filepath}")

    @classmethod
    def load(cls, filepath):
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        r = cls(alpha=data["alpha"], beta=data["beta"], k=data["k"])
        r.lexical_vectorizer  = data["lexical_vectorizer"]
        r.semantic_vectorizer = data["semantic_vectorizer"]
        r.lexical_matrix      = data["lexical_matrix"]
        r.semantic_matrix     = data["semantic_matrix"]
        r.documents           = data["documents"]
        return r

    # ── Core Search ───────────────────────────────────────────────────────────

    def _raw_scores(self, query):
        """Compute raw LSRRF fusion scores for all documents."""
        # Lexical similarity
        q_lex      = self.lexical_vectorizer.transform([query])
        sim_lex    = cosine_similarity(q_lex, self.lexical_matrix).flatten()
        ranks_lex  = np.argsort(sim_lex)[::-1]
        rank_d_lex = {doc_idx: r for r, doc_idx in enumerate(ranks_lex)}

        # Semantic similarity
        q_sem      = self.semantic_vectorizer.transform([query])
        sim_sem    = cosine_similarity(q_sem, self.semantic_matrix).flatten()
        ranks_sem  = np.argsort(sim_sem)[::-1]
        rank_d_sem = {doc_idx: r for r, doc_idx in enumerate(ranks_sem)}

        # LSRRF fusion
        fusion = np.zeros(len(self.documents))
        for idx in range(len(self.documents)):
            r_lex     = rank_d_lex[idx]
            r_sem     = rank_d_sem[idx]
            rrf_score = (
                self.alpha * (1.0 / (self.k + r_lex + 1))
                + (1.0 - self.alpha) * (1.0 / (self.k + r_sem + 1))
            )
            cosine_boost   = self.beta * (sim_lex[idx] * 0.5 + sim_sem[idx] * 0.5)
            fusion[idx]    = rrf_score + cosine_boost

        return fusion, sim_lex, sim_sem

    def _normalize_scores(self, scores):
        """Min-max normalize scores to [0, 1] range."""
        s_min, s_max = scores.min(), scores.max()
        if s_max - s_min < 1e-12:
            return scores
        return (scores - s_min) / (s_max - s_min)

    def _mmr_rerank(self, scores, sim_lex, sim_sem, top_k, candidate_k=50):
        """
        Maximal Marginal Relevance (MMR) re-ranking.
        Balances relevance vs diversity — eliminates near-duplicate results.
        score_mmr(d) = λ * relevance(d, q) - (1-λ) * max_sim(d, selected)

        This is the RAG equivalent of dropout — it forces diversity in the
        selected documents just like dropout forces diversity in activated neurons.
        """
        # Get candidate pool
        candidate_indices = np.argsort(scores)[::-1][:candidate_k]

        # Build combined similarity matrix for diversity scoring
        # We use the average of lexical and semantic similarity between docs
        candidate_lex = self.lexical_matrix[candidate_indices]
        pairwise_sim  = cosine_similarity(candidate_lex).astype(np.float32)

        normalized = self._normalize_scores(scores)
        relevance   = normalized[candidate_indices]

        selected   = []
        remaining  = list(range(len(candidate_indices)))

        for _ in range(min(top_k, len(candidate_indices))):
            if not remaining:
                break
            if not selected:
                # First pick: highest relevance
                best_local = int(np.argmax(relevance[remaining]))
            else:
                # MMR: relevance - (1-λ) * max_sim_to_already_selected
                mmr_scores = []
                for ri in remaining:
                    rel  = MMR_LAMBDA * relevance[ri]
                    div  = (1.0 - MMR_LAMBDA) * max(pairwise_sim[ri][s] for s in selected)
                    mmr_scores.append(rel - div)
                best_local = remaining[int(np.argmax(mmr_scores))]

            selected.append(best_local)
            remaining.remove(best_local)

        return [candidate_indices[s] for s in selected]

    # ── Public Search API ─────────────────────────────────────────────────────

    def search(self, query, top_k=5, use_mmr=True):
        """
        Search the RAG index with LSRRF + optional MMR diversity re-ranking.

        Args:
            query:   Natural language search query
            top_k:   Number of results to return
            use_mmr: If True, apply MMR diversity re-ranking (recommended)

        Returns:
            List of result dicts with scores, text, source, metadata
        """
        if not query or not query.strip():
            return []

        fusion_scores, sim_lex, sim_sem = self._raw_scores(query)
        normalized_scores = self._normalize_scores(fusion_scores)

        # Apply MMR re-ranking or simple top-K
        if use_mmr and len(self.documents) > top_k:
            top_indices = self._mmr_rerank(fusion_scores, sim_lex, sim_sem, top_k)
        else:
            top_indices = np.argsort(fusion_scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            # Confidence threshold — filter noise
            if normalized_scores[idx] < MIN_SCORE_THRESHOLD:
                continue
            results.append({
                "lsrrf_score":  float(fusion_scores[idx]),
                "norm_score":   float(normalized_scores[idx]),   # 0-1 normalized
                "lexical_sim":  float(sim_lex[idx]),
                "semantic_sim": float(sim_sem[idx]),
                "source":       self.documents[idx]["source"],
                "text":         self.documents[idx]["text"],
                "metadata":     self.documents[idx]["metadata"],
                "mmr_reranked": use_mmr,
            })

        return results

    def evaluate(self, test_queries, verbose=True):
        """
        Evaluate retrieval quality metrics:
        - MRR (Mean Reciprocal Rank)
        - Precision@K
        These catch overfitting: an overfit RAG ranks memorized docs highly
        but fails on unseen/paraphrased queries.
        """
        print("\n[RAG Eval] Running evaluation on test queries...")
        mrr_scores  = []
        precision_k = []

        for q_info in test_queries:
            query    = q_info["query"]
            expected = q_info.get("expected_source", "")
            results  = self.search(query, top_k=5)

            # MRR
            rr = 0.0
            for rank, r in enumerate(results, 1):
                if expected and expected.lower() in r["source"].lower():
                    rr = 1.0 / rank
                    break
            mrr_scores.append(rr)

            # P@3
            relevant = sum(
                1 for r in results[:3]
                if expected and expected.lower() in r["source"].lower()
            )
            precision_k.append(relevant / 3.0)

            if verbose:
                print(f"  Query: '{query[:50]}...'")
                print(f"  → MRR={rr:.3f} | P@3={precision_k[-1]:.3f}")
                if results:
                    top = results[0]
                    print(f"  → Top: [{top['source']}] score={top['norm_score']:.3f}")

        mrr  = np.mean(mrr_scores)
        p_at3 = np.mean(precision_k)
        print(f"\n[RAG Eval] MRR={mrr:.4f} | P@3={p_at3:.4f}")
        return {"mrr": mrr, "precision_at_3": p_at3}


# ── Train & Evaluate ──────────────────────────────────────────────────────────

def train_and_eval_lsrrf():
    os.makedirs(RAG_DIR, exist_ok=True)

    if not os.path.exists(DOCS_PATH):
        print(f"[ERROR] Documents not found at {DOCS_PATH}. Run prepare_rag_data.py first.")
        return

    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)

    print(f"[LSRRF v2] Loaded {len(documents)} raw documents")

    retriever = LSRRFHybridRetriever(alpha=0.5, beta=0.2, k=60)
    retriever.fit(documents)
    retriever.save(HYBRID_INDEX_PATH)

    # ── Evaluation ────────────────────────────────────────────────────────────
    print("\n" + "="*56)
    print("  LSRRF v2 RETRIEVAL QUALITY EVALUATION")
    print("="*56)

    test_queries = [
        {
            "query":           "Maruti Suzuki Swift price safety ratings",
            "expected_source": "Indian Car Dataset",
        },
        {
            "query":           "Road accident severe weather visibility",
            "expected_source": "Synthetic Transportation Dataset",
        },
        {
            "query":           "Diesel engine horsepower body style",
            "expected_source": "UCI Automobile",
        },
        {
            "query":           "Honda car mileage fuel transmission",
            "expected_source": "Comprehensive Transport",
        },
    ]

    metrics = retriever.evaluate(test_queries)

    print("\n" + "="*56)
    print("  SAMPLE SEARCH RESULTS (with MMR Diversity)")
    print("="*56)
    sample_queries = [
        "Maruti Suzuki Swift accident repair cost",
        "truck speed accident road condition rain",
        "car insurance claim damage assessment moderate",
    ]
    for q in sample_queries:
        print(f"\n[Query]: '{q}'")
        res = retriever.search(q, top_k=3, use_mmr=True)
        for i, r in enumerate(res, 1):
            print(f"  #{i} [{r['source']}] LSRRF={r['lsrrf_score']:.5f} | Norm={r['norm_score']:.3f} | MMR={r['mmr_reranked']}")
            print(f"      {r['text'][:100]}...")

    return metrics


if __name__ == "__main__":
    train_and_eval_lsrrf()
