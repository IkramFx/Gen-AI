import os

from dotenv import load_dotenv


def main() -> None:
    from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

    load_dotenv()
    llm = ChatOpenAI(model="SenseNova 6.8 Flash-Lite", api_key=os.environ["OPENAI_API_KEY"])
    facts_prompt = ChatPromptTemplate.from_messages([
        ("system", "Extract exactly 3 key facts and return a JSON object with a 'facts' list."),
        ("human", "{text}"),
    ])
    quiz_prompt = ChatPromptTemplate.from_messages([
        ("system", "Generate one quiz question for each fact. Return a JSON object with a 'questions' list."),
        ("human", "Facts: {facts}"),
    ])
    facts_chain = facts_prompt | llm | JsonOutputParser()
    quiz_chain = quiz_prompt | llm | JsonOutputParser()
    text = "RAG combines retrieval and generation. Vector databases store embeddings. Fine-tuning changes model weights."
    facts = facts_chain.invoke({"text": text})["facts"]
    questions = quiz_chain.invoke({"facts": "\n".join(facts)})["questions"]
    print({"facts": facts, "questions": questions})


if __name__ == "__main__":
    main()
