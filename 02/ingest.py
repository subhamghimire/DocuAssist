from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import os

load_dotenv()

def load_documents(path="../docs"):
    docs = []
    for filename in os.listdir(path):
        fullpath = os.path.join(path, filename)

        if filename.endswith(".pdf"):
            loader = PyPDFLoader(fullpath)
            docs.extend(loader.load())

        elif filename.endswith(".txt"):
            loader = TextLoader(fullpath)
            docs.extend(loader.load())

    return docs

def ingest():
    print("Loading documents...")
    documents = load_documents()

    print("Chunking...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)

    print("Embedding and storing in Chroma...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="vectorstore"
    )

    print("Done. Vector DB created.")

if __name__ == "__main__":
    ingest()
