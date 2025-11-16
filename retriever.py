from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

PERSIST_DIR = "vectorstore"
EMBED_MODEL = "text-embedding-3-small"
MAX_SEMANTIC_RESULTS = 8

# load vectorstore once
embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

def semantic_search(query: str, k=MAX_SEMANTIC_RESULTS):
    """Return documents from Chroma semantic search."""
    docs = db.similarity_search(query, k=k)
    return docs

def keyword_boost(query: str, docs=None):
    """Simple keyword score: counts keyword occurrences in doc text and sort."""
    if docs is None:
        docs = semantic_search(query, k=MAX_SEMANTIC_RESULTS)
    q_terms = [t.lower() for t in query.split()]
    scored = []
    for d in docs:
        text = d.page_content.lower()
        score = sum(text.count(term) for term in q_terms)
        scored.append((score, d))
    # sort descending by keyword count (but keep semantic as base)
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for s, d in scored]

def hybrid_retrieve(query: str, k=5):
    """Hybrid retrieval: semantic -> keyword boost -> return top k"""
    sem = semantic_search(query, k=MAX_SEMANTIC_RESULTS)
    kv_boosted = keyword_boost(query, docs=sem)
    return kv_boosted[:k]
