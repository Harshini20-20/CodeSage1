# CodeSage

CodeSage helps you explore Python codebases by asking questions about uploaded Python files or ZIP archives. It retrieves relevant code and uses a local Ollama model to generate answers. Uploaded code is treated as data and is never executed.

## Features

- Upload Python files or ZIP archives for indexing.
- Parse Python with AST and create structure-aware code chunks.
- Generate Sentence Transformers embeddings and store them in ChromaDB.
- Retrieve code by similarity and answer questions with RAG using a local Ollama LLM.
- Review static diagnostics for syntax errors and undefined names, with file and line details, suggested fixes, a diagnostic summary, and source-line previews.
- Evaluate retrieval with Precision@K, Recall@K, and MRR; review answer correctness and a faithfulness proxy, plus response times.
- Compare existing retrieval, AST-aware chunking, MMR, and hybrid retrieval methods.
- Use the Streamlit interface to upload, query, review diagnostics, and run evaluations.

## Tech Stack

Python, Streamlit, Python AST, Sentence Transformers, ChromaDB, LangChain, Pyflakes, and Ollama.

## How It Works

Upload Python files or a ZIP archive. CodeSage parses and chunks the source, embeds the chunks, and stores them in ChromaDB. For each question, it retrieves similar code and passes that context to a local Ollama model to generate an answer. Static diagnostics and RAG evaluation are available in the app.

## Installation

Requires Python 3.10+ and Ollama. In PowerShell, clone the project and install its dependencies:

```powershell
git clone https://github.com/maria1-data/CodeSage.git
cd CodeSage
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install Ollama separately, then run `ollama pull llama3.2:3b` to download the default model. Settings can be changed in a local `.env` file using the variables in `.env.example`.

## Run the Application

From the project folder with the virtual environment activated:

```powershell
python -m streamlit run app.py
```

## Project Status

All phases from **1A to 1J are completed**.
