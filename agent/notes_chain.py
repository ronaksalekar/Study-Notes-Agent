from __future__ import annotations

from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from agent.model_config import build_gemini_chat_model


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
DIRECT_NOTES_MAX_CHARS = 32000
DEFAULT_MAX_CHUNKS_PER_BATCH = 6
DEFAULT_MAX_CHARS_PER_BATCH = 14000


def _load_prompt_template(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def _join_chunks_text(chunks: list) -> str:
    return "\n\n".join(chunk.page_content.strip() for chunk in chunks if chunk.page_content.strip())


def can_generate_notes_directly(raw_text: str) -> bool:
    return len(raw_text) <= DIRECT_NOTES_MAX_CHARS


def _build_chunk_batches(
    chunks: list,
    max_chunks_per_batch: int = DEFAULT_MAX_CHUNKS_PER_BATCH,
    max_chars_per_batch: int = DEFAULT_MAX_CHARS_PER_BATCH,
) -> list[str]:
    batches: list[str] = []
    current_batch: list[str] = []
    current_chars = 0

    for chunk in chunks:
        chunk_text = chunk.page_content.strip()
        if not chunk_text:
            continue

        projected_chars = current_chars + len(chunk_text)
        if current_batch and (
            len(current_batch) >= max_chunks_per_batch or projected_chars > max_chars_per_batch
        ):
            batches.append("\n\n".join(current_batch))
            current_batch = [chunk_text]
            current_chars = len(chunk_text)
            continue

        current_batch.append(chunk_text)
        current_chars = projected_chars

    if current_batch:
        batches.append("\n\n".join(current_batch))

    return batches


def estimate_notes_request_count(chunks: list) -> int:
    raw_text = _join_chunks_text(chunks)
    if not raw_text:
        return 0
    if can_generate_notes_directly(raw_text):
        return 1

    batches = _build_chunk_batches(chunks)
    if len(batches) == 1:
        return 1
    return len(batches) + 1


def build_notes_chunk_chain():
    template = _load_prompt_template("notes_chunk_prompt.txt")
    prompt = PromptTemplate(input_variables=["text"], template=template)
    llm = build_gemini_chat_model("GEMINI_NOTES_MODEL", temperature=0.0, max_tokens=450)
    return prompt | llm | StrOutputParser()


def build_notes_chain():
    template = _load_prompt_template("notes_prompt.txt")
    prompt = PromptTemplate(input_variables=["text"], template=template)
    llm = build_gemini_chat_model("GEMINI_NOTES_MODEL", temperature=0.1, max_tokens=900)
    return prompt | llm | StrOutputParser()


def generate_notes(chain, chunks: list) -> str:
    raw_text = _join_chunks_text(chunks)
    if not raw_text:
        raise ValueError("The input document is empty after loading.")

    if can_generate_notes_directly(raw_text):
        return chain.invoke({"text": raw_text}).strip()

    batches = _build_chunk_batches(chunks)
    chunk_chain = build_notes_chunk_chain()
    chunk_extractions = []

    for index, batch_text in enumerate(batches, start=1):
        extracted = chunk_chain.invoke({"text": batch_text}).strip()
        chunk_extractions.append(f"## Source Batch {index}\n{extracted}")

    combined_extractions = "\n\n".join(chunk_extractions)
    return chain.invoke({"text": combined_extractions}).strip()
