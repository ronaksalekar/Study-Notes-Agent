from __future__ import annotations

import json
from pathlib import Path

from agent.loader import load_document
from agent.notes_chain import build_notes_chain, generate_notes
from agent.quiz_chain import build_quiz_chain, generate_quiz, recommend_quiz_count


def run_pipeline(file_path: str, output_dir: str = "outputs") -> tuple[str, list]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    source_path = Path(file_path)
    base_name = source_path.stem

    print(f"Loading: {source_path}")
    chunks = load_document(str(source_path))
    print(f"  -> {len(chunks)} chunks loaded")

    print("Generating study notes...")
    notes_chain = build_notes_chain()
    notes = generate_notes(notes_chain, chunks)

    notes_path = output_path / f"{base_name}_notes.md"
    notes_path.write_text(notes, encoding="utf-8")
    print(f"  -> Notes saved to {notes_path}")

    print("Generating quiz questions...")
    quiz_chain = build_quiz_chain()
    quiz = generate_quiz(quiz_chain, notes, num_questions=recommend_quiz_count(notes))

    quiz_path = output_path / f"{base_name}_quiz.json"
    quiz_path.write_text(json.dumps(quiz, indent=2), encoding="utf-8")
    print(f"  -> Quiz saved to {quiz_path}")

    return notes, quiz
