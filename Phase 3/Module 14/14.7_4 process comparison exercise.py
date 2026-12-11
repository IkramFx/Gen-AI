import os
import time

from crewai import Agent, Crew, Process, Task
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def run_process(process: Process, llm) -> tuple[float, str]:
    agents = [
        Agent(role="Planner", goal="Plan work", backstory="Project planner", llm=llm),
        Agent(role="Writer", goal="Write content", backstory="Technical writer", llm=llm),
        Agent(role="Reviewer", goal="Review content", backstory="Technical editor", llm=llm),
    ]
    tasks = [
        Task(description="Plan a technical article about RAG.", expected_output="Outline.", agent=agents[0]),
        Task(description="Write the article from the outline.", expected_output="Article draft.", agent=agents[1]),
        Task(description="Review the article draft.", expected_output="Review report.", agent=agents[2]),
    ]
    crew = Crew(agents=agents, tasks=tasks, process=process, verbose=False)
    start = time.perf_counter()
    result = str(crew.kickoff())
    return time.perf_counter() - start, result


def main() -> None:
    load_dotenv()
    llm = ChatOpenAI(model="gpt-4o", api_key=os.environ["OPENAI_API_KEY"])
    for process in [Process.sequential, Process.hierarchical]:
        elapsed, output = run_process(process, llm)
        print(f"{process}: {elapsed:.2f}s\n{output[:300]}...")


if __name__ == "__main__":
    main()
