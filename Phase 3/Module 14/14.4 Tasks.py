from crewai import Agent, Task


def make_tasks(researcher: Agent, writer: Agent, reviewer: Agent) -> tuple[Task, Task, Task]:
    research_task = Task(
        description="Research the current state of RAG, including variants and production challenges.",
        expected_output="A structured Markdown research report.",
        agent=researcher,
    )
    writing_task = Task(
        description="Using the research report, write a developer guide for production RAG systems.",
        expected_output="A publication-ready Markdown guide of 600-800 words.",
        agent=writer,
        context=[research_task],
    )
    review_task = Task(
        description="Review the guide for accuracy, completeness, clarity, and audience fit.",
        expected_output="A structured review report with a final verdict.",
        agent=reviewer,
        context=[writing_task],
    )
    return research_task, writing_task, review_task
