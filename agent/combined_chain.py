from __future__ import annotations

import json
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from agent.model_config import build_gemini_chat_model
from agent.quiz_chain import _extract_json


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
NOTES_MARKER = "### NOTES"
QUIZ_MARKER = "### QUIZ"


def _load_prompt_template(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def build_notes_and_quiz_chain():
    template = _load_prompt_template("notes_and_quiz_prompt.txt")
    prompt = PromptTemplate(input_variables=["text", "num_questions"], template=template)
    llm = build_gemini_chat_model("GEMINI_NOTES_MODEL", temperature=0.1, max_tokens=1200)
    return prompt | llm | StrOutputParser()


def generate_notes_and_quiz(chain, text: str, num_questions: int) -> tuple[str, list]:
    raw = chain.invoke({"text": text, "num_questions": num_questions}).strip()
    if NOTES_MARKER not in raw or QUIZ_MARKER not in raw:
        raise ValueError("Combined output did not include the expected notes and quiz sections.")

    _, after_notes = raw.split(NOTES_MARKER, 1)
    notes_part, quiz_part = after_notes.split(QUIZ_MARKER, 1)

    notes = notes_part.strip()
    quiz = json.loads(_extract_json(quiz_part))
    if not isinstance(quiz, list):
        raise ValueError("Quiz output must be a JSON list.")

    return notes, quiz
