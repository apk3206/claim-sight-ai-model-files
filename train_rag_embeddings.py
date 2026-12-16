import os
import json
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = r"d:\probleam"
RAG_DIR = os.path.join(BASE_DIR, "rag_database")
DOCS_PATH = os.path.join(RAG_DIR, "unified_rag_documents.json")
INDEX_PATH = os.path.join(RAG_DIR, "rag_index.pkl")

def build_vector_index():
    print("=== Training Digital Intelligence & RAG Index ===")
    
    if not os.path.exists(DOCS_PATH):
        print(f"[ERROR] Documents file not found: {DOCS_PATH}")
        return
        
    with open(DOCS_PATH, 'r', encoding='utf-8') as f:
        documents = json.load(f)
        
    print(f"Loaded {len(documents)} raw document chunks for indexing.")
    
    # Extract text content for TF-IDF Vectorizer
    corpus = [doc['text'] for doc in documents]
    
    # Train the TF-IDF Vectorizer (character & word n-grams for typo robustness)
    print("Fitting TF-IDF Vectorizer on document corpus...")
    vectorizer = TfidfVectorizer(
        analyzer='word',
        ngram_range=(1, 2),
        min_df=1,
        stop_words='english'
    )
    
    tfidf_matrix = vectorizer.fit_transform(corpus)
    print(f"TF-IDF Matrix shape: {tfidf_matrix.shape}")
    
    # Save the trained model, TF-IDF matrix, and raw documents
    index_data = {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "documents": documents
    }
    
    with open(INDEX_PATH, 'wb') as f:
        pickle.dump(index_data, f)
        
    print(f"[RAG Index Built] Successfully saved trained RAG model to {INDEX_PATH}")

if __name__ == "__main__":
    build_vector_index()
