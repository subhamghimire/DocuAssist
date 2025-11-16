from langchain_core.prompts import ChatPromptTemplate

summary_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert at summarizing text."),
    ("user", "Summarize the following text in 3–4 sentences:\n\n{content}")
])

bullet_prompt = ChatPromptTemplate.from_messages([
    ("system", "You turn content into clean bullet points."),
    ("user", "Convert the following into bullet points:\n\n{content}")
])

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite text to be clear, modern, and concise."),
    ("user", "Rewrite the following text:\n\n{content}")
])

title_prompt = ChatPromptTemplate.from_messages([
    ("system", "You generate short, catchy titles."),
    ("user", "Generate a title for this text:\n\n{content}")
])
