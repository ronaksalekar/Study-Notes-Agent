from __future__ import annotations

import json
import html
import re
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi

from agent.combined_chain import build_notes_and_quiz_chain, generate_notes_and_quiz
from agent.loader import load_document
from agent.model_config import get_gemini_api_key, is_gemini_model_not_found_error, is_gemini_quota_error, parse_gemini_model_not_found_error, parse_gemini_quota_error
from agent.notes_chain import build_notes_chain, estimate_notes_request_count, generate_notes
from agent.quiz_chain import build_quiz_chain, generate_quiz, recommend_quiz_count

load_dotenv()

APP_TITLE = "Study Notes Agent"
NOTES_FILENAME = "study-notes-agent_notes.md"
QUIZ_FILENAME = "study-notes-agent_quiz.json"
MERMAID_BLOCK_PATTERN = re.compile(r"```mermaid\s*(.*?)```", re.IGNORECASE | re.DOTALL)
VISUAL_DIAGRAM_SECTION_PATTERN = re.compile(
    r"## Visual Diagram \(if applicable\)\s*(?:Not applicable\s*)?",
    re.IGNORECASE,
)
FREE_TIER_WARNING_THRESHOLD = 10
COMBINED_GENERATION_MAX_CHARS = 36000


def can_use_combined_generation(raw_text: str) -> bool:
    return len(raw_text) <= COMBINED_GENERATION_MAX_CHARS


def estimate_total_request_count(
    chunks: list,
    raw_text: str,
    generate_notes_output: bool,
    generate_quiz_output: bool,
) -> int:
    total_requests = 0

    if generate_notes_output and generate_quiz_output and can_use_combined_generation(raw_text):
        return 1

    if generate_notes_output:
        total_requests += estimate_notes_request_count(chunks)
        if generate_quiz_output:
            total_requests += 1
    elif generate_quiz_output:
        total_requests += 1

    return total_requests


def format_quota_error(error: Exception, estimated_requests: int | None = None) -> str:
    details = parse_gemini_quota_error(error)
    model_name = details.get("model_name") or "the configured Gemini model"
    message_parts = [f"Gemini quota exceeded for `{model_name}`."]

    if details.get("daily_limit"):
        message_parts.append(
            f"The error reports a free-tier limit of {details['daily_limit']} requests for this model."
        )

    if estimated_requests:
        label = "request" if estimated_requests == 1 else "requests"
        message_parts.append(f"This run was estimated to use about {estimated_requests} {label}.")

    if details.get("retry_after"):
        message_parts.append(
            f"Google asked for a retry after about {details['retry_after']:.1f} seconds, but free-tier exhaustion may still block the next call."
        )

    message_parts.append(
        "Wait for quota to reset, use a billed Gemini key, or switch `GEMINI_MODEL`, `GEMINI_NOTES_MODEL`, or `GEMINI_QUIZ_MODEL` to another model available on your account."
    )
    return " ".join(message_parts)


def format_model_not_found_error(error: Exception) -> str:
    details = parse_gemini_model_not_found_error(error)
    model_name = details.get("model_name") or "the configured Gemini model"
    return (
        f"Gemini model `{model_name}` is not available for this API. "
        "Update `.env` to a supported model such as `gemini-2.5-flash-lite` or another model enabled on your account."
    )


st.set_page_config(
    page_title=APP_TITLE,
    page_icon=":books:",
    layout="wide",
)


st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Serif:wght@400;600&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">

    <style>

    :root{
    --bg-main:#0b0e10;
    --bg-panel:#12161a;
    --accent:#8bff9c;
    --accent-dim:#3ddc84;
    --text-main:#e6edf3;
    --text-dim:#9da7b3;
    --border:rgba(255,255,255,0.08);
    --grid:rgba(255,255,255,0.04);
    }

    [data-testid="stAppViewContainer"]{
    background:
    radial-gradient(circle at 20% 0%, rgba(61,220,132,0.08), transparent 40%),
    radial-gradient(circle at 80% 20%, rgba(61,220,132,0.05), transparent 45%),
    linear-gradient(180deg,#0b0e10,#060809);
    color:var(--text-main);
    font-family:'IBM Plex Serif',serif;
    }

    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    #MainMenu{
    display:none !important;
    }

    .block-container{
    max-width:1100px;
    padding-top:1.25rem;
    padding-bottom:3rem;
    animation:fadeIn 0.6s ease forwards;
    }

    @keyframes fadeIn{
    from{opacity:0; transform:translateY(8px);}
    to{opacity:1; transform:translateY(0);}
    }

    .hero{
    background:var(--bg-panel);
    border:1px solid var(--border);
    border-radius:18px;
    padding:1.8rem;
    position:relative;
    overflow:hidden;
    margin-bottom:1.25rem;
    }

    .hero:before{
    content:"";
    position:absolute;
    inset:0;
    background-image:
    linear-gradient(var(--grid) 1px, transparent 1px),
    linear-gradient(90deg,var(--grid) 1px, transparent 1px);
    background-size:40px 40px;
    opacity:.25;
    pointer-events:none;
    }

    .hero-title{
    font-size:2.4rem;
    font-weight:600;
    letter-spacing:-0.03em;
    margin:0;
    color:var(--accent);
    font-family:'JetBrains Mono',monospace;
    }

    .hero-copy{
    margin-top:.6rem;
    color:var(--text-dim);
    max-width:720px;
    font-size:.95rem;
    }

    .meta-grid{
    display:grid;
    grid-template-columns:repeat(3,1fr);
    gap:1.2rem;
    margin-top:1.3rem;
    }

    .meta-card{
    background:#0d1114;
    border:1px solid var(--border);
    border-radius:14px;
    padding:.9rem 1rem;
    transition:all .25s ease;
    }

    .meta-card:hover{
    border-color:var(--accent-dim);
    transform:translateY(-2px);
    }

    .meta-label{
    font-size:.7rem;
    letter-spacing:.1em;
    text-transform:uppercase;
    color:var(--text-dim);
    margin-bottom:.2rem;
    }

    .meta-value{
    font-size:.95rem;
    font-weight:600;
    color:var(--text-main);
    }

    .panel{
    background:var(--bg-panel);
    border:1px solid var(--border);
    border-radius:16px;
    padding:1.2rem 1.3rem;
    margin-bottom:1rem;
    }

    .panel-title{
    font-family:'JetBrains Mono',monospace;
    font-size:1rem;
    letter-spacing:.08em;
    color:var(--accent);
    margin:0;
    }

    .panel-copy{
    color:var(--text-dim);
    font-size:.9rem;
    margin-top:.3rem;
    }

    [data-testid="stHorizontalBlock"]{
    gap:1.15rem;
    }

    .section-gap{
    height:1rem;
    }

    .stTabs [data-baseweb="tab-list"]{
    gap:.75rem;
    margin-bottom:.7rem;
    }

    .stTabs [data-baseweb="tab-border"]{
    display:none !important;
    }

    .stTabs [data-baseweb="tab-highlight"]{
    background:transparent !important;
    }

    .stTabs [data-baseweb="tab"]{
    background:#0d1114;
    border:1px solid var(--border);
    border-radius:999px;
    padding:.45rem .9rem;
    color:var(--text-dim);
    font-family:'JetBrains Mono',monospace;
    }

    .stTabs [aria-selected="true"]{
    background:var(--accent);
    color:#08120c;
    border-color:var(--accent);
    }

    .stTabs button[role="tab"]::after{
    display:none !important;
    }

    .stButton>button,
    .stFormSubmitButton>button{
    background:var(--accent);
    color:#06110a;
    border-radius:999px;
    border:none;
    padding:.6rem 1.2rem;
    font-family:'JetBrains Mono',monospace;
    font-weight:600;
    transition:all .2s ease;
    }

    .stButton>button:hover,
    .stFormSubmitButton>button:hover{
    transform:translateY(-1px);
    background:#a7ffb3;
    }

    .stDownloadButton>button{
    background:#0d1114;
    border:1px solid var(--border);
    border-radius:999px;
    color:var(--text-main);
    }

    .stTextInput input,
    .stTextArea textarea,
    .stFileUploader{
    background:#0d1114;
    border:1px solid var(--border);
    border-radius:12px;
    color:var(--text-main);
    }

    .stFileUploader{
    margin:.75rem 0 1rem 0;
    }

    .stCheckbox{
    background:#0d1114;
    border:1px solid var(--border);
    border-radius:12px;
    padding:.6rem .8rem;
    }

    .stCheckbox input[type="checkbox"]{
    accent-color:var(--accent);
    }

    .stRadio label{
    background:#0d1114;
    border:1px solid var(--border);
    border-radius:10px;
    padding:.55rem .8rem;
    }

    .stExpander{
    background:#0d1114;
    border:1px solid var(--border);
    border-radius:12px;
    }

    @media (max-width:900px){
    .meta-grid{grid-template-columns:1fr;}
    }

    </style>
    """,
    unsafe_allow_html=True,
)


def extract_video_id(url: str) -> str | None:
    parsed = urlparse(url.strip())

    if parsed.hostname in {"www.youtube.com", "youtube.com", "m.youtube.com"}:
        return parse_qs(parsed.query).get("v", [None])[0]

    if parsed.hostname == "youtu.be":
        return parsed.path.lstrip("/") or None

    return None


def get_youtube_transcript(url: str) -> str:
    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL.")

    api = YouTubeTranscriptApi()
    if hasattr(api, "fetch"):
        transcript = api.fetch(video_id)
        return " ".join(snippet.text for snippet in transcript)

    transcript = YouTubeTranscriptApi.get_transcript(video_id)
    return " ".join(entry["text"] for entry in transcript)


def chunks_from_text(text: str) -> list:
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            delete=False,
            encoding="utf-8",
        ) as handle:
            handle.write(text)
            temp_path = Path(handle.name)

        return load_document(str(temp_path))
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def chunks_from_uploaded_file(uploaded_file) -> list:
    suffix = Path(uploaded_file.name).suffix or ".txt"
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(uploaded_file.getbuffer())
            temp_path = Path(handle.name)

        return load_document(str(temp_path))
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def _normalize_answer(value: str) -> str:
    return " ".join(
        "".join(character.lower() if character.isalnum() else " " for character in value).split()
    )


def _is_short_answer_correct(user_answer: str, expected_answer: str) -> bool:
    user_normalized = _normalize_answer(user_answer)
    expected_normalized = _normalize_answer(expected_answer)

    if not user_normalized:
        return False
    if user_normalized == expected_normalized:
        return True
    if len(user_normalized) >= 4 and (
        user_normalized in expected_normalized or expected_normalized in user_normalized
    ):
        return True
    return False


def extract_mermaid_blocks(markdown_text: str) -> tuple[str, list[str]]:
    diagrams = [match.group(1).strip() for match in MERMAID_BLOCK_PATTERN.finditer(markdown_text)]
    cleaned_notes = MERMAID_BLOCK_PATTERN.sub("", markdown_text)
    cleaned_notes = VISUAL_DIAGRAM_SECTION_PATTERN.sub("", cleaned_notes)
    cleaned_notes = re.sub(r"\n{3,}", "\n\n", cleaned_notes).strip()
    return cleaned_notes, diagrams


def render_mermaid_diagram(diagram_code: str, diagram_id: str) -> None:
    safe_diagram = html.escape(diagram_code)
    components.html(
        f"""
        <div class="mermaid" id="{diagram_id}">{safe_diagram}</div>
        <script type="module">
            import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
            mermaid.initialize({{ startOnLoad: true, theme: 'dark' }});
            mermaid.run({{ querySelector: '#{diagram_id}' }});
        </script>
        """,
        height=420,
        scrolling=False,
    )
    st.code(diagram_code, language="mermaid")


def render_quiz(quiz_result: list) -> None:
    st.caption("Answer the questions and submit to check your score.")
    with st.form("quiz_form"):
        for index, question in enumerate(quiz_result, start=1):
            st.markdown(f"**Q{index}. {question['question']}**")
            if question.get("type") == "mcq" and "options" in question:
                st.radio(
                    "Choose one option",
                    options=question["options"],
                    key=f"quiz_answer_{index}",
                    index=None,
                    label_visibility="collapsed",
                )
            else:
                st.text_input(
                    "Type your answer",
                    key=f"quiz_answer_{index}",
                    label_visibility="collapsed",
                    placeholder="Write your answer here",
                )
            if index != len(quiz_result):
                st.markdown("---")

        submitted = st.form_submit_button("Submit Answers", type="primary")

    if not submitted:
        return

    score = 0
    for index, question in enumerate(quiz_result, start=1):
        user_answer = st.session_state.get(f"quiz_answer_{index}", "")
        expected_answer = str(question.get("answer", "")).strip()
        is_mcq = question.get("type") == "mcq" and "options" in question

        if is_mcq:
            selected_prefix = str(user_answer).split(".", 1)[0].strip() if user_answer else ""
            is_correct = selected_prefix == expected_answer
        else:
            is_correct = _is_short_answer_correct(str(user_answer), expected_answer)

        if is_correct:
            score += 1

        if is_correct:
            st.success(f"Q{index}: Correct")
        else:
            st.error(f"Q{index}: Incorrect")
        st.caption(f"Expected answer: {expected_answer}")

    st.info(f"Score: {score} / {len(quiz_result)}")


def run_generation(chunks: list, generate_notes_output: bool, generate_quiz_output: bool) -> None:
    notes_result = None
    quiz_result = None
    raw_text = "\n\n".join(chunk.page_content for chunk in chunks)
    question_count = recommend_quiz_count(raw_text)

    st.session_state["notes_result"] = None
    st.session_state["quiz_result"] = None
    st.session_state["quiz_count"] = question_count

    if generate_notes_output and generate_quiz_output and can_use_combined_generation(raw_text):
        with st.spinner("Generating study notes and quiz..."):
            combined_chain = build_notes_and_quiz_chain()
            notes_result, quiz_result = generate_notes_and_quiz(
                combined_chain,
                raw_text,
                num_questions=question_count,
            )
        st.session_state["notes_result"] = notes_result
        st.session_state["quiz_result"] = quiz_result
    else:
        if generate_notes_output:
            with st.spinner("Generating study notes..."):
                notes_chain = build_notes_chain()
                notes_result = generate_notes(notes_chain, chunks)
            st.session_state["notes_result"] = notes_result

        if generate_quiz_output:
            quiz_source = notes_result if notes_result else raw_text
            with st.spinner("Generating quiz questions..."):
                quiz_chain = build_quiz_chain()
                quiz_result = generate_quiz(quiz_chain, quiz_source, num_questions=question_count)
            st.session_state["quiz_result"] = quiz_result

    for index in range(1, 21):
        answer_key = f"quiz_answer_{index}"
        if answer_key in st.session_state:
            del st.session_state[answer_key]


if "notes_result" not in st.session_state:
    st.session_state["notes_result"] = None
if "quiz_result" not in st.session_state:
    st.session_state["quiz_result"] = None
if "quiz_count" not in st.session_state:
    st.session_state["quiz_count"] = None


st.markdown('<div class="app-shell">', unsafe_allow_html=True)
st.markdown(
    """
    <section class="hero">
        <p class="hero-title">study-notes-agent</p>
        <p class="hero-copy">
            Turn raw lecture material into structured notes and revision quizzes with a clean Gemini-powered workflow.
        </p>
        <div class="meta-grid">
            <div class="meta-card">
                <div class="meta-label">Inputs</div>
                <div class="meta-value">PDF, text, markdown, YouTube, pasted text</div>
            </div>
            <div class="meta-card">
                <div class="meta-label">Outputs</div>
                <div class="meta-value">Study notes, diagrams, and interactive quiz</div>
            </div>
            <div class="meta-card">
                <div class="meta-label">Model</div>
                <div class="meta-value">Gemini free-tier friendly</div>
            </div>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="panel">
        <p class="panel-title">Input</p>
        <p class="panel-copy">Choose one source and generate the outputs you need.</p>
    </section>
    """,
    unsafe_allow_html=True,
)
st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

file_tab, youtube_tab, paste_tab = st.tabs(["PDF / Text file", "YouTube link", "Paste text"])

uploaded_file = None
youtube_url = ""
pasted_text = ""

with file_tab:
    uploaded_file = st.file_uploader(
        "Drag and drop your file here",
        type=["pdf", "txt", "md"],
        help="Supports PDF, plain text, and markdown files.",
    )
    if uploaded_file:
        st.success(f"Loaded: {uploaded_file.name}")

with youtube_tab:
    youtube_url = st.text_input(
        "YouTube lecture URL",
        placeholder="https://www.youtube.com/watch?v=...",
    )

with paste_tab:
    pasted_text = st.text_area(
        "Paste your lecture notes or transcript",
        height=220,
        placeholder="Paste your lecture content here...",
    )

st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
st.markdown(
    """
    <section class="panel">
        <p class="panel-title">Generate</p>
        <p class="panel-copy">Select the output format and run the pipeline.</p>
    </section>
    """,
    unsafe_allow_html=True,
)
st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns([1.1, 1.1, 2])
with col1:
    gen_notes = st.checkbox("Study notes", value=True)
with col2:
    gen_quiz = st.checkbox("Quiz questions", value=True)
with col3:
    st.caption("Quiz length adjusts automatically to the size of the source content.")

run = st.button("Run Study Notes Agent", type="primary")

if run:
    if not get_gemini_api_key():
        st.error("GEMINI_API_KEY is missing. Add it to your .env file before running the app.")
        st.stop()

    if not gen_notes and not gen_quiz:
        st.warning("Select at least one output to generate.")
        st.stop()

    chunks = None
    estimated_requests = None

    try:
        if uploaded_file is not None:
            chunks = chunks_from_uploaded_file(uploaded_file)
        elif youtube_url.strip():
            with st.spinner("Fetching transcript..."):
                transcript_text = get_youtube_transcript(youtube_url)
            st.success(f"Transcript fetched: {len(transcript_text.split())} words")
            chunks = chunks_from_text(transcript_text)
        elif pasted_text.strip():
            chunks = chunks_from_text(pasted_text)
        else:
            st.warning("Provide an input file, YouTube URL, or pasted text.")
            st.stop()

        raw_text = "\n\n".join(chunk.page_content for chunk in chunks)
        estimated_requests = estimate_total_request_count(chunks, raw_text, gen_notes, gen_quiz)
        if estimated_requests:
            request_label = "request" if estimated_requests == 1 else "requests"
            mode_hint = " Combined prompt mode is enabled." if gen_notes and gen_quiz and can_use_combined_generation(raw_text) else ""
            st.info(
                f"Loaded {len(chunks)} chunks. Estimated Gemini API usage for this run: {estimated_requests} {request_label}.{mode_hint}"
            )
            if estimated_requests >= FREE_TIER_WARNING_THRESHOLD:
                st.warning(
                    "If you are using Gemini free tier, this run may consume a large share of your quota. Reduce the source size, generate one output at a time, or switch to another model/key before retrying."
                )

        run_generation(chunks, gen_notes, gen_quiz)
    except Exception as exc:
        if is_gemini_quota_error(exc):
            st.error(format_quota_error(exc, estimated_requests=estimated_requests))
        elif is_gemini_model_not_found_error(exc):
            st.error(format_model_not_found_error(exc))
        else:
            st.error(f"Generation failed: {exc}")


notes_result = st.session_state.get("notes_result")
quiz_result = st.session_state.get("quiz_result")

if notes_result or quiz_result:
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <section class="panel">
            <p class="panel-title">Output</p>
            <p class="panel-copy">Review the generated content and download it when needed.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    active_tabs = []
    if notes_result:
        active_tabs.append("Study notes")
    if quiz_result:
        active_tabs.append("Quiz")

    output_tabs = st.tabs(active_tabs)
    tab_index = 0

    if notes_result:
        with output_tabs[tab_index]:
            cleaned_notes, diagrams = extract_mermaid_blocks(notes_result)
            st.markdown(cleaned_notes)
            if diagrams:
                st.markdown("### Visual Diagram")
                for index, diagram in enumerate(diagrams, start=1):
                    render_mermaid_diagram(diagram, diagram_id=f"mermaid-diagram-{index}")
            st.download_button(
                label="Download notes (.md)",
                data=notes_result,
                file_name=NOTES_FILENAME,
                mime="text/markdown",
            )
        tab_index += 1

    if quiz_result:
        with output_tabs[tab_index]:
            if st.session_state.get("quiz_count"):
                st.caption(f"Generated {st.session_state['quiz_count']} questions based on source size.")
            render_quiz(quiz_result)
            st.download_button(
                label="Download quiz (.json)",
                data=json.dumps(quiz_result, indent=2),
                file_name=QUIZ_FILENAME,
                mime="application/json",
            )

st.markdown("</div>", unsafe_allow_html=True)





