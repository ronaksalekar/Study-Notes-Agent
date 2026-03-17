# Study Notes Agent

Study Notes Agent converts lecture material into revision-friendly study notes and quiz questions using Gemini through LangChain. It supports PDFs, text files, markdown notes, pasted content, and YouTube lecture transcripts.

The project includes:
- A Streamlit web app for interactive use
- A CLI pipeline for local file-based generation
- Markdown notes output
- JSON quiz output
- Mermaid diagram rendering when the generated notes include a visual flow or relationship map

## Features

- Generate structured study notes from raw lecture content
- Generate revision quizzes with MCQ and short-answer questions
- Accept input from PDF, `.txt`, `.md`, pasted text, or YouTube links
- Download notes as Markdown and quiz data as JSON
- Show estimated Gemini request usage before running
- Reduce free-tier API usage by combining notes and quiz generation when possible

## Tech Stack

- Python
- Streamlit
- LangChain
- Google Gemini API
- PyPDF
- YouTube Transcript API

## Project Structure

```text
study-notes-agent/
|-- agent/
|   |-- __init__.py
|   |-- combined_chain.py
|   |-- loader.py
|   |-- model_config.py
|   |-- notes_chain.py
|   |-- pipeline.py
|   `-- quiz_chain.py
|-- prompts/
|   |-- notes_and_quiz_prompt.txt
|   |-- notes_chunk_prompt.txt
|   |-- notes_prompt.txt
|   `-- quiz_prompt.txt
|-- .env.example
|-- .gitignore
|-- app.py
|-- main.py
|-- README.md
`-- requirements.txt
```

## Requirements

Before setup, make sure you have:
- Python 3.10 or newer
- A Gemini API key
- `pip`

## Setup

### 1. Download the project

Either clone the repository:

```bash
git clone <your-repo-url>
cd study-notes-agent
```

Or download the ZIP from GitHub and extract it.

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Windows CMD:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file from the example file:

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS / Linux:

```bash
cp .env.example .env
```

Then open `.env` and set your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Optional model overrides:

```env
GEMINI_MODEL=gemini-2.5-flash-lite
GEMINI_NOTES_MODEL=gemini-2.5-flash-lite
GEMINI_QUIZ_MODEL=gemini-2.5-flash-lite
```

## Run the App

Start the Streamlit UI:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Run the CLI

Generate notes and quiz from a local file:

```bash
python main.py path\to\lecture.pdf
python main.py path\to\notes.txt --output-dir outputs
```

Generated files are written to the `outputs/` folder.

## How to Use

In the Streamlit app, you can:
- Upload a PDF, text file, or markdown file
- Paste lecture text directly
- Provide a YouTube lecture URL to fetch a transcript
- Choose whether to generate notes, quiz questions, or both
- Review output in the browser and download results

## Environment Variables

- `GEMINI_API_KEY`: Primary Gemini API key
- `GOOGLE_API_KEY`: Alternative supported key name
- `GEMINI_MODEL`: Default model for all generation
- `GEMINI_NOTES_MODEL`: Override the model used for notes generation
- `GEMINI_QUIZ_MODEL`: Override the model used for quiz generation

## Notes on Quotas

Gemini free-tier quotas are limited and depend on the model. This project now estimates request usage before generation and uses a combined prompt path for notes plus quiz generation when possible to reduce request count.

If you hit quota errors:
- Wait for the quota window to reset
- Use a billing-enabled Gemini key
- Switch to a different available Gemini model in `.env`
- Generate only one output at a time for large inputs

## Preparing for GitHub

This folder is ready to publish with:
- `.env` ignored so local API keys are not committed
- `.env.example` included for other users
- Virtual environment, cache, logs, and editor folders ignored

Recommended first push:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```

## License

Add a license before publishing publicly if you want others to reuse or modify the project.
