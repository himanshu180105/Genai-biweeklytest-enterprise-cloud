from __future__ import annotations

import argparse
import json

from .core import RAGAssistant
from .questions import ASSESSMENT_QUESTIONS


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the TitanCloud PDF runbook.")
    parser.add_argument("question", nargs="?", help="Question to answer from the assigned PDF")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run the five assessment questions",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    if not args.all and not args.question:
        parser.error("provide a question or use --all")

    assistant = RAGAssistant()
    items = ASSESSMENT_QUESTIONS if args.all else [("answer", args.question)]
    outputs = [
        {"id": question_id, "question": question, **assistant.answer(question)}
        for question_id, question in items
    ]

    if args.json:
        print(json.dumps(outputs, ensure_ascii=False, indent=2))
        return

    for index, item in enumerate(outputs):
        if index:
            print()
        print(f"{item['id']}: {item['question']}")
        print(f"Answer: {item['answer']}")
        print(f"Sources: {', '.join(item['sources']) if item['sources'] else '[]'}")


if __name__ == "__main__":
    main()
