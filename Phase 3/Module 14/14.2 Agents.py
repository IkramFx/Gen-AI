import os

from crewai import Agent
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def main() -> None:
    load_dotenv()
    llm = ChatOpenAI(model="gpt-4o", api_key=os.environ["OPENAI_API_KEY"])
    Agent(
        role="AI Research Analyst",
        goal="Find accurate and current information on AI topics.",
        backstory="Senior AI research analyst known for precise, cited work.",
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=5,
    )
    Agent(
        role="Technical Content Writer",
        goal="Write clear, accurate developer content.",
        backstory="Technical writer with a software engineering background.",
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
    Agent(
        role="Content Quality Reviewer",
        goal="Ensure accuracy, completeness, and publication readiness.",
        backstory="Meticulous editor who checks facts and clarity.",
        llm=llm,
        verbose=True,
        allow_delegation=True,
    )
    print("CrewAI agents created.")


if __name__ == "__main__":
    main()
