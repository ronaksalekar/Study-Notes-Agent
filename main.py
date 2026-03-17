from __future__ import annotations

import argparse

from dotenv import load_dotenv

from agent.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate study notes and a quiz from a lecture PDF or text file."
    )
    parser.add_argument("file_path", help="Path to the input lecture file (.pdf, .txt, .md)")
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where generated notes and quiz files will be written.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    notes, quiz = run_pipeline(args.file_path, output_dir=args.output_dir)

    print("\n--- NOTES PREVIEW ---")
    print(notes[:500])

    print("\n--- QUIZ PREVIEW ---")
    for question in quiz[:2]:
        print(f"Q: {question['question']}")
        print(f"A: {question['answer']}\n")


if __name__ == "__main__":
    main()
