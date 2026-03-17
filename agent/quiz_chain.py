from __future__ import annotations

import json
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from agent.model_config import build_gemini_chat_model


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _load_prompt_template(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def _extract_json(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Quiz output did not contain a JSON array.")
    return cleaned[start : end + 1]


def recommend_quiz_count(text: str) -> int:
    word_count = len(text.split())
    if word_count <= 1200:
        return 3
    if word_count <= 3000:
        return 5
    if word_count <= 7000:
        return 6
    return 8


def build_quiz_chain():
    template = _load_prompt_template("quiz_prompt.txt")
    prompt = PromptTemplate(input_variables=["notes", "num_questions"], template=template)
    llm = build_gemini_chat_model("GEMINI_QUIZ_MODEL", temperature=0.1, max_tokens=700)
    return prompt | llm | StrOutputParser()


def generate_quiz(chain, notes: str, num_questions: int | None = None) -> list:
    question_count = num_questions or recommend_quiz_count(notes)
    raw = chain.invoke({"notes": notes, "num_questions": question_count})
    parsed = json.loads(_extract_json(raw))
    if not isinstance(parsed, list):
        raise ValueError("Quiz output must be a JSON list.")
    return parsed
