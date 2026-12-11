import os

from crewai import Agent, Crew, Process, Task
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def main() -> None:
    load_dotenv()
    llm = ChatOpenAI(model="gpt-4o", api_key=os.environ["OPENAI_API_KEY"])
    manager = Agent(
        role="AI Content Production Manager",
        goal="Coordinate specialists and enforce quality.",
        backstory="Experienced content production manager.",
        llm=llm,
        allow_delegation=True,
    )
    researcher = Agent(
        role="AI Research Analyst",
        goal="Research vector databases thoroughly.",
        backstory="Senior researcher in LLM systems.",
        llm=llm,
    )
    writer = Agent(
        role="Technical Writer",
        goal="Write a concise technical brief.",
        backstory="Technical writer with Python and ML experience.",
        llm=llm,
    )
    task = Task(
        description="Produce a technical brief on vector databases for production RAG.",
        expected_output="A structured Markdown brief of 400-500 words.",
        agent=manager,
    )
    crew = Crew(
        agents=[manager, researcher, writer],
        tasks=[task],
        process=Process.hierarchical,
        manager_agent=manager,
        verbose=False,
    )
    print(crew.kickoff())


if __name__ == "__main__":
    main()
