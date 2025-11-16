# Simple RAG

This module implements a simple Retrieval-Augmented Generation (RAG) pipeline:

- Ingests `.pdf` and `.txt` files from the `../docs` directory
- Splits content into chunks and stores embeddings in a local Chroma DB
- Lets you ask a question and get an answer grounded in the retrieved context

## Usage

1) Ingest documents (PDF and TXT supported):
```bash
cd 02
python ingest.py
```

2) Ask a question:
```bash
cd 02
python query.py "What projects has Shekhar worked on?"
```

Notes:
- Ensure your OpenAI API key is available (e.g., `.env` with `OPENAI_API_KEY=`).
- Documents should be placed under `../docs`.
- Vector store persists under `02/vectorstore`.


