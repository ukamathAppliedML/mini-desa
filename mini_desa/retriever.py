"""
Mini-DESA Retriever Module

Supports multiple retrieval methods:
- BM25: Sparse lexical matching
- E5: Dense semantic embeddings  
- Hybrid: Score fusion of BM25 + E5
"""

from typing import List, Dict, Optional
import numpy as np


class BM25Retriever:
    """BM25 sparse retriever using lexical matching."""
    
    def __init__(self):
        self.corpus = []
        self.bm25 = None
        self._indexed = False
    
    def index(self, documents: List[Dict]):
        """Index documents for retrieval."""
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise ImportError("Please install rank_bm25: pip install rank_bm25")
        
        self.corpus = documents
        tokenized = [doc.get("text", "").lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized)
        self._indexed = True
        print(f"Indexed {len(documents)} documents with BM25")
        
    def search(self, query: str, k: int = 3) -> List[Dict]:
        """Search for relevant documents."""
        if not self._indexed:
            raise RuntimeError("Must call index() before search()")
        
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.corpus[i] for i in top_indices if scores[i] > 0]
    
    def __len__(self):
        return len(self.corpus)


class E5Retriever:
    """Dense retriever using E5 embeddings for semantic matching."""
    
    def __init__(self, model_name: str = "intfloat/e5-small-v2"):
        self.model_name = model_name
        self.encoder = None
        self.corpus = []
        self.embeddings = None
        self._indexed = False
    
    def _load_encoder(self):
        """Lazy load the encoder model."""
        if self.encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError("Please install sentence-transformers: pip install sentence-transformers")
            print(f"Loading {self.model_name}...")
            self.encoder = SentenceTransformer(self.model_name)
    
    def index(self, documents: List[Dict]):
        """Index documents with dense embeddings."""
        self._load_encoder()
        self.corpus = documents
        
        # E5 requires "passage: " prefix for documents
        texts = [f"passage: {d.get('text', '')[:512]}" for d in documents]
        self.embeddings = self.encoder.encode(texts, show_progress_bar=True)
        self._indexed = True
        print(f"Indexed {len(documents)} documents with E5 embeddings")
        
    def search(self, query: str, k: int = 3) -> List[Dict]:
        """Search using cosine similarity."""
        if not self._indexed:
            raise RuntimeError("Must call index() before search()")
        
        # E5 requires "query: " prefix for queries
        q_emb = self.encoder.encode([f"query: {query}"])[0]
        scores = np.dot(self.embeddings, q_emb)
        top_indices = np.argsort(scores)[::-1][:k]
        return [self.corpus[i] for i in top_indices if scores[i] > 0.3]
    
    def __len__(self):
        return len(self.corpus)


class HybridRetriever:
    """Hybrid retriever combining BM25 and E5 scores."""
    
    def __init__(self, bm25_weight: float = 0.5, e5_model: str = "intfloat/e5-small-v2"):
        self.bm25_weight = bm25_weight
        self.e5_weight = 1.0 - bm25_weight
        self.bm25 = BM25Retriever()
        self.e5 = E5Retriever(model_name=e5_model)
        self.corpus = []
        self._indexed = False
    
    def index(self, documents: List[Dict]):
        """Index documents with both BM25 and E5."""
        self.corpus = documents
        self.bm25.index(documents)
        self.e5.index(documents)
        self._indexed = True
        print(f"Indexed {len(documents)} documents with Hybrid retriever (BM25 + E5)")
    
    def search(self, query: str, k: int = 3) -> List[Dict]:
        """Search using score fusion."""
        if not self._indexed:
            raise RuntimeError("Must call index() before search()")
        
        # Get BM25 scores
        bm25_tokens = query.lower().split()
        bm25_scores = self.bm25.bm25.get_scores(bm25_tokens)
        bm25_scores = bm25_scores / (bm25_scores.max() + 1e-10)  # Normalize
        
        # Get E5 scores
        q_emb = self.e5.encoder.encode([f"query: {query}"])[0]
        e5_scores = np.dot(self.e5.embeddings, q_emb)
        e5_scores = (e5_scores - e5_scores.min()) / (e5_scores.max() - e5_scores.min() + 1e-10)
        
        # Fuse scores
        combined = self.bm25_weight * bm25_scores + self.e5_weight * e5_scores
        top_indices = np.argsort(combined)[::-1][:k]
        
        return [self.corpus[i] for i in top_indices if combined[i] > 0.1]
    
    def __len__(self):
        return len(self.corpus)


class SimpleRetriever:
    """Simple keyword-based retriever (no dependencies, fallback only)."""
    
    def __init__(self):
        self.corpus = []
        self._indexed = False
    
    def index(self, documents: List[Dict]):
        """Index documents."""
        self.corpus = documents
        self._indexed = True
        print(f"Indexed {len(documents)} documents with simple keyword matching")
    
    def search(self, query: str, k: int = 3) -> List[Dict]:
        """Simple keyword matching search."""
        if not self._indexed:
            raise RuntimeError("Must call index() before search()")
        
        query_words = set(query.lower().split())
        scored = []
        
        for doc in self.corpus:
            text = doc.get("text", "").lower()
            score = sum(1 for w in query_words if w in text)
            if score > 0:
                scored.append((score, doc))
        
        scored.sort(key=lambda x: -x[0])
        return [doc for _, doc in scored[:k]]
    
    def __len__(self):
        return len(self.corpus)


def create_retriever(retriever_type: str = "bm25", **kwargs):
    """
    Create a retriever instance.
    
    Args:
        retriever_type: One of "bm25", "e5", "hybrid", "simple"
        **kwargs: Additional arguments (e.g., bm25_weight for hybrid)
    
    Returns:
        Retriever instance
    
    Examples:
        >>> retriever = create_retriever("bm25")
        >>> retriever = create_retriever("e5")
        >>> retriever = create_retriever("hybrid", bm25_weight=0.5)
    """
    retriever_type = retriever_type.lower()
    
    if retriever_type == "bm25":
        try:
            from rank_bm25 import BM25Okapi
            return BM25Retriever()
        except ImportError:
            print("Warning: rank_bm25 not installed, using simple retriever")
            return SimpleRetriever()
    
    elif retriever_type == "e5" or retriever_type == "dense":
        model_name = kwargs.get("model_name", "intfloat/e5-small-v2")
        return E5Retriever(model_name=model_name)
    
    elif retriever_type == "hybrid":
        bm25_weight = kwargs.get("bm25_weight", 0.5)
        e5_model = kwargs.get("e5_model", "intfloat/e5-small-v2")
        return HybridRetriever(bm25_weight=bm25_weight, e5_model=e5_model)
    
    elif retriever_type == "simple":
        return SimpleRetriever()
    
    else:
        raise ValueError(f"Unknown retriever type: {retriever_type}. Choose from: bm25, e5, hybrid, simple")


# Backward compatibility alias
Retriever = BM25Retriever
