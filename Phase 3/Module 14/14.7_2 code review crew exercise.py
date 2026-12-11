import os

from crewai import Agent, Crew, Process, Task
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def main() -> None:
    load_dotenv()
    llm = ChatOpenAI(model="gpt-4o", api_key=os.environ["OPENAI_API_KEY"])
    developer = Agent(role="Developer", goal="Review or improve code", backstory="Senior Python developer", llm=llm)
    security = Agent(role="Security Reviewer", goal="Identify vulnerabilities", backstory="Application security expert", llm=llm)
    performance = Agent(role="Performance Reviewer", goal="Identify performance issues", backstory="Performance engineer", llm=llm)
    lead = Agent(role="Lead", goal="Merge feedback into a report", backstory="Engineering lead", llm=llm)
    snippet = "def query(user_input):\n    return db.execute(\"SELECT * FROM users WHERE name = '\" + user_input + \"'\")"
    tasks = [
        Task(description=f"Review implementation correctness for:\n{snippet}", expected_output="Developer notes.", agent=developer),
        Task(description=f"Check security vulnerabilities in:\n{snippet}", expected_output="Security findings.", agent=security, context=[]),
        Task(description=f"Check efficiency concerns in:\n{snippet}", expected_output="Performance findings.", agent=performance, context=[]),
        Task(description="Merge reviewer findings into one final report.", expected_output="Prioritised final code review report.", agent=lead, context=[]),
    ]
    crew = Crew(agents=[developer, security, performance, lead], tasks=tasks, process=Process.sequential)
    print(crew.kickoff())


if __name__ == "__main__":
    main()
