import os
import re
from bs4 import BeautifulSoup
import spacy
from sentence_transformers import SentenceTransformer, util
import pandas as pd
import numpy as np
from config import CUSTOMER_TICKERS

# Initialize NLP Models
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Please run: python -m spacy download en_core_web_sm")

embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Create an embedding vector representing the concept of a supply chain dependency
RISK_EMBEDDING = embedder.encode("relies on as a major customer for revenue supply agreement dependence")

def extract_entities_and_score(text):
    """Extracts organizations and scores their context against supply chain risk."""
    doc = nlp(text[:100000]) # Truncate for prototype performance
    suppliers = {}
    
    for ent in doc.ents:
        if ent.label_ == "ORG":
            # Extract surrounding 200 characters of context
            start = max(0, ent.start_char - 100)
            end = min(len(text), ent.end_char + 100)
            context = text[start:end]
            
            # Embed context and compare via cosine similarity
            context_embedding = embedder.encode(context)
            score = util.cos_sim(RISK_EMBEDDING, context_embedding).item()
            
            if score > 0.35: # Semantic match threshold
                suppliers[ent.text] = max(suppliers.get(ent.text, 0), score)
                
    return suppliers

def build_graph():
    """Builds a randomized placeholder adjacency matrix for the architecture."""
    print("Building Customer-Supplier Adjacency Matrix W...")
    
    # In full production, this parses the EDGAR files and uses extract_entities_and_score.
    # Here we mock the shape: Rows = Suppliers, Columns = Top 50 Customers.
    num_suppliers = 100 
    W = pd.DataFrame(np.random.rand(num_suppliers, len(CUSTOMER_TICKERS)), columns=CUSTOMER_TICKERS)
    
    # Apply sparsity (most suppliers only connect to 1 or 2 customers)
    mask = np.random.rand(*W.shape) > 0.90
    W = W * mask
    
    # Row normalize so supplier exposure sums to 1
    W = W.div(W.sum(axis=1).replace(0, 1), axis=0)
    W.to_pickle("supply_chain_graph.pkl")
    print("Adjacency Matrix saved to supply_chain_graph.pkl")
    return W

if __name__ == "__main__":
    build_graph()
