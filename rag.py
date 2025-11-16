from dotenv import load_dotenv
from retriever import hybrid_retrieve
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import sys

load_dotenv()

LLM_MODEL = "gpt-4o-mini"
llm = ChatOpenAI(model=LLM_MODEL, temperature=0.0)

PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are an expert assistant. Use ONLY the provided context to answer. If the answer is not present, say you don't know. Return only the answer."),
    ("user", "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer in a concise, factual style.")
])

def build_context_snippets(docs, max_chars=2000):
    # combine top docs into a single context string but keep it under max_chars
    parts = []
    total = 0
    sources = set()
    for d in docs:
        text = d.page_content.strip()
        if not text:
            continue
        if total + len(text) > max_chars:
            # take a prefix
            remain = max_chars - total
            if remain <= 0:
                break
            parts.append(text[:remain])
            total += remain
            sources.add(d.metadata.get("parent_source") or d.metadata.get("source") or "unknown")
            break
        parts.append(text)
        total += len(text)
        sources.add(d.metadata.get("parent_source") or d.metadata.get("source") or "unknown")
    context = "\n\n---\n\n".join(parts)
    return context, list(sources)

def rag_answer(question: str):
    docs = hybrid_retrieve(question, k=6)
    if not docs:
        return "No relevant documents found."

    # optional local compression: take only top N docs' most relevant sentences via LLM
    # for brevity we combine into context
    context, sources = build_context_snippets(docs, max_chars=3000)

    chain = PROMPT | llm
    resp = chain.invoke({"context": context, "question": question})
    answer = resp.content.strip()
    # append sources if not already present in answer
    if not answer.lower().strip().endswith("sources:"):
        answer = answer + "\n\nSOURCES: " + ", ".join(sources)
    return answer

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python rag.py \"your question\"")
        sys.exit(1)
    q = sys.argv[1]
    print("Question:", q)
    print("Answer:\n")
    print(rag_answer(q))
