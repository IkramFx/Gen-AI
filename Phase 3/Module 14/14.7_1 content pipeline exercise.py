import os

from crewai import Agent, Crew, Process, Task
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def main() -> None:
    load_dotenv()
    llm = ChatOpenAI(model="gpt-4o", api_key=os.environ["OPENAI_API_KEY"])
    researcher = Agent(role="Researcher", goal="Find key facts", backstory="Technical researcher", llm=llm)
    outliner = Agent(role="Outline Writer", goal="Structure the post", backstory="Content strategist", llm=llm)
    writer = Agent(role="Full Writer", goal="Write the complete post", backstory="Technical blog writer", llm=llm)
    research = Task(
        description="Research fine-tuning versus RAG for the topic: practical guide to fine-tuning vs RAG.",
        expected_output="Key points and trade-offs.",
        agent=researcher,
    )
    outline = Task(
        description="Create an outline from the research.",
        expected_output="Structured Markdown outline.",
        agent=outliner,
        context=[research],
    )
    final_task = Task(
        description="Write the complete technical blog post from the outline.",
        expected_output="A polished Markdown blog post.",
        agent=writer,
        context=[outline],
    )
    crew = Crew(
        agents=[researcher, outliner, writer],
        tasks=[research, outline, final_task],
        process=Process.sequential,
    )
    print(crew.kickoff())


if __name__ == "__main__":
    main()
