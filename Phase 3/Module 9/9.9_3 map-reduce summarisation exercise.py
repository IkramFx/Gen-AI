import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter


def main() -> None:
    load_dotenv()
    llm = ChatOpenAI(model="SenseNova 6.8 Flash-Lite", api_key=os.environ["OPENAI_API_KEY"])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Summarise the text concisely."),
        ("human", "{text}"),
    ])
    chain = prompt | llm | StrOutputParser()
    text = "Retrieval-Augmented Generation. " * 300
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_text(text)
    chunk_summaries = [chain.invoke({"text": chunk}) for chunk in chunks]
    final_summary = chain.invoke({"text": "\n".join(chunk_summaries)})
    print(final_summary)


if __name__ == "__main__":
    main()