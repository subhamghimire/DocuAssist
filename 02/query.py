from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
import sys

load_dotenv()

# Load vector store
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db = Chroma(
    persist_directory="vectorstore",
    embedding_function=embeddings
)

prompt_template = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Use only the provided context to answer."),
    ("user",
     "Context:\n{context}\n\nQuestion: {question}")
])

llm = ChatOpenAI(model="gpt-4o-mini")

def ask(question: str):
    # Step 1: retrieve documents
    docs = db.similarity_search(question, k=4)
    context = "\n\n".join([d.page_content for d in docs])

    # Step 2: send to LLM
    chain = prompt_template | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    print("Answer:\n")
    print(response.content)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python query.py \"Please provide a question\"")
    else:
        ask(sys.argv[1])
