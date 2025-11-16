import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

load_dotenv()

DOCS_FOLDER = "docs"
PERSIST_DIR = "vectorstore"

CHILD_CHUNK_SIZE = 400
CHILD_CHUNK_OVERLAP = 80
PARENT_CHUNK_SIZE = 1800
PARENT_CHUNK_OVERLAP = 200

def load_documents(folder_path=DOCS_FOLDER):
    documents = []
    for filename in sorted(os.listdir(folder_path)):
        filepath = os.path.join(folder_path, filename)
        if not os.path.isfile(filepath):
            continue
        name = filename.lower()
        try:
            if name.endswith(".pdf"):
                loader = PyPDFLoader(filepath)
                docs = loader.load()
                for d in docs:
                    d.metadata["source"] = filename
                documents.extend(docs)
            elif name.endswith(".txt") or name.endswith(".md"):
                loader = TextLoader(filepath, encoding="utf-8")
                docs = loader.load()
                for d in docs:
                    d.metadata["source"] = filename
                documents.extend(docs)
        except Exception as e:
            print(f"Warning: failed to load {filename}: {e}")
    return documents

def parent_child_split(documents):
    # create parent chunks (larger) and child chunks (smaller)
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=PARENT_CHUNK_SIZE,
        chunk_overlap=PARENT_CHUNK_OVERLAP
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHILD_CHUNK_SIZE,
        chunk_overlap=CHILD_CHUNK_OVERLAP
    )

    parent_chunks = parent_splitter.split_documents(documents)
    # create child chunks from parent and set parent_id metadata
    child_chunks = []
    for i, p in enumerate(parent_chunks):
        children = child_splitter.split_text(p.page_content)
        for j, child_text in enumerate(children):
            # using simple dict-like Document
            md = dict(p.metadata) if hasattr(p, "metadata") else {}
            md.update({"parent_id": f"parent_{i}", "parent_source": md.get("source")})
            child_chunks.append(Document(page_content=child_text, metadata=md))
    return parent_chunks, child_chunks

def ingest():
    print("Loading documents...")
    docs = load_documents()
    if not docs:
        print("No documents found in docs/ directory.")
        return

    print(f"Loaded {len(docs)} base documents.")
    parents, children = parent_child_split(docs)
    print(f"Created {len(parents)} parent chunks and {len(children)} child chunks.")

    print("Embedding and persisting to Chroma...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    # persist all child chunks (for retrieval) but include parent metadata
    Chroma.from_documents(documents=children, embedding=embeddings, persist_directory=PERSIST_DIR)
    print(f"Done. Vectorstore saved to {PERSIST_DIR}")

if __name__ == "__main__":
    ingest()
