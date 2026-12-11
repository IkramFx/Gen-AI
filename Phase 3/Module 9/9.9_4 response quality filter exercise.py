import os
import re

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma


def main() -> None:
    load_dotenv()
    llm = ChatOpenAI(
        model="SenseNova 6.8 Flash-Lite",
        api_key=os.environ["OPENAI_API_KEY"],
    )

    documents = [
        Document(page_content="RAG stands for Retrieval-Augmented Generation."),
        Document(page_content="RAG retrieves external knowledge at inference time."),
        Document(page_content="Fine-tuning changes model weights by training on task-specific data."),
        Document(page_content="Fine-tuning bakes knowledge into weights, while RAG retrieves it dynamically."),
    ]

    from langchain_openai import OpenAIEmbeddings

    embeddings = OpenAIEmbeddings(
        model="SenseNova 6.8 Flash-Lite",
        api_key=os.environ["OPENAI_API_KEY"],
    )
    vectorstore = Chroma.from_documents(documents, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer only from the provided context. If unsupported, say \"I don't have that information.\" Context:\n{context}"),
        ("human", "{question}"),
    ])
    answer_chain = answer_prompt | llm | StrOutputParser()

    score_prompt = ChatPromptTemplate.from_messages([
        ("system", "Score the answer's groundedness from 0 to 10 using only the retrieved context. Return exactly two lines: SCORE=<integer> and REASON=<one short sentence>."),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:\n{answer}"),
    ])
    score_chain = score_prompt | llm | StrOutputParser()

    def format_context(items: list[Document]) -> str:
        return "\n\n".join(item.page_content for item in items)

    questions = [
        "What does RAG stand for?",
        "How is RAG different from fine-tuning?",
        "What is the capital of France?",
    ]

    for question in questions:
        context_docs = retriever.invoke(question)
        context = format_context(context_docs)
        answer = answer_chain.invoke({"context": context, "question": question})
        assessment = score_chain.invoke({
            "context": context,
            "question": question,
            "answer": answer,
        })
        score_match = re.search(r"SCORE\s*[=:]\s*(\d{1,2})", assessment, re.IGNORECASE)
        score = min(int(score_match.group(1)), 10) if score_match else 0
        print({"answer": answer, "groundedness_score": score})


if __name__ == "__main__":
    main()
