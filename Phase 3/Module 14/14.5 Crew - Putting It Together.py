import os

from crewai import Agent, Crew, Process, Task
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def main() -> None:
    load_dotenv()
    llm = ChatOpenAI(model="gpt-4o", api_key=os.environ["OPENAI_API_KEY"])
    researcher = Agent(role="AI Research Analyst", goal="Research AI topics.", backstory="Senior researcher.", llm=llm)
    writer = Agent(role="Technical Writer", goal="Write clear technical content.", backstory="Developer-focused writer.", llm=llm)
    reviewer = Agent(role="Content Reviewer", goal="Verify quality and accuracy.", backstory="Meticulous technical editor.", llm=llm)
    research_task = Task(
        description="Research the current state of RAG.",
        expected_output="A structured research report.",
        agent=researcher,
    )
    writing_task = Task(
        description="Write a production RAG developer guide using the research report.",
        expected_output="A publication-ready guide.",
        agent=writer,
        context=[research_task],
    )
    review_task = Task(
        description="Review the guide and provide actionable feedback.",
        expected_output="A review report with a final verdict.",
        agent=reviewer,
        context=[writing_task],
    )
    crew = Crew(
        agents=[researcher, writer, reviewer],
        tasks=[research_task, writing_task, review_task],
        process=Process.sequential,
        verbose=False,
        memory=False,
    )
    result = crew.kickoff()
    print("CREW OUTPUT:\n", result)
    for task in crew.tasks:
        print(f"\n{task.agent.role}: {str(task.output)[:200]}...")


if __name__ == "__main__":
    main()
