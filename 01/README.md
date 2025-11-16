# Warmup for RAG

This module is a lightweight warmup for Retrieval-Augmented Generation (RAG). It helps you practice core text transformations you'll later use in a RAG system:

- Summarize a passage into a concise abstract
- Produce clear bullet points
- Rewrite the text for clarity or tone
- Generate a short, catchy title

The script reads from a file you pass in or from standard input.

## Usage

```bash
cd 01
python main.py sample.txt
```

Or run it interactively:

```bash
cd 01
python main.py
# then paste your text and press Enter (Ctrl+D to end input on macOS/Linux)
```

Requirements:
- Ensure your OpenAI API key is available (e.g., `.env` with `OPENAI_API_KEY=`).


