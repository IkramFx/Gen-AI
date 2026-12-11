def run_react_with_limit(tool_calls: list[str], max_calls: int = 8) -> str:
    for index, tool_call in enumerate(tool_calls, start=1):
        if index > max_calls:
            return "Reached step limit."
        if tool_call == "final_answer":
            return "Final answer reached."
    return "Reached step limit."


if __name__ == "__main__":
    print(run_react_with_limit(["calculator"] * 9))
