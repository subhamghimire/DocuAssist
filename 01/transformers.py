from langchain_openai import ChatOpenAI
from prompts import summary_prompt, bullet_prompt, rewrite_prompt, title_prompt

llm = ChatOpenAI(model="gpt-4o-mini")

def summarize(content: str):
    chain = summary_prompt | llm
    return chain.invoke({"content": content}).content

def bullet_points(content: str):
    chain = bullet_prompt | llm
    return chain.invoke({"content": content}).content

def rewrite(content: str):
    chain = rewrite_prompt | llm
    return chain.invoke({"content": content}).content

def generate_title(content: str):
    chain = title_prompt | llm
    return chain.invoke({"content": content}).content
