import os
import pickle
import json
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = r"d:\probleam"
INDEX_PATH = os.path.join(BASE_DIR, "rag_database", "rag_index.pkl")

def load_rag_index():
    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(f"RAG Index not found at {INDEX_PATH}. Please run train_rag_embeddings.py first.")
    
    with open(INDEX_PATH, 'rb') as f:
        return pickle.load(f)

def query_intelligence(query_text, top_k=3):
    index = load_rag_index()
    vectorizer = index["vectorizer"]
    tfidf_matrix = index["tfidf_matrix"]
    documents = index["documents"]
    
    # Vectorize the input query
    query_vector = vectorizer.transform([query_text])
    
    # Compute cosine similarities
    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
    
    # Get top-k matches
    top_indices = similarities.argsort()[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        results.append({
            "score": float(similarities[idx]),
            "text": documents[idx]["text"],
            "source": documents[idx]["source"],
            "metadata": documents[idx]["metadata"]
        })
    return results

def print_intelligence_report(query):
    print(f"\n==================================================")
    print(f"DIGITAL INTELLIGENCE RAG REPORT")
    print(f"Query: '{query}'")
    print(f"==================================================")
    
    try:
        results = query_intelligence(query)
        for i, match in enumerate(results, 1):
            print(f"\n[Match {i}] (Confidence Score: {match['score']:.4f})")
            print(f"Source: {match['source']}")
            print(f"Details: {match['text']}")
    except Exception as e:
        print(f"[ERROR] Failed to query intelligence engine: {e}")

if __name__ == "__main__":
    # Test query 1: Indian Car Specs
    print_intelligence_report("Maruti Suzuki Swift price safety rating petrol")
    
    # Test query 2: Transportation Metrics
    print_intelligence_report("Road ID RD-285 traffic density average speed weather")
