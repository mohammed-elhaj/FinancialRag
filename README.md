# Saudi Procurement Law Assistant (Arabic / English RAG)

[![tests](https://github.com/mohammed-elhaj/FinancialRag/actions/workflows/tests.yml/badge.svg)](https://github.com/mohammed-elhaj/FinancialRag/actions/workflows/tests.yml)

A retrieval-augmented question-answering app for Saudi Arabia's **Government Tenders and Procurement Law** and its **Implementing Regulations**. Ask a question in Arabic or English and it answers from the law itself, citing the article, chapter and section it relied on.

This repository is an early prototype of the procurement-law assistant now live at [muan.sa](https://muan.sa/).

## Why article-level indexing

Legal answers are only useful if they can be checked. Instead of cutting the law into fixed-size chunks, each **article** is stored as its own document with structured metadata, so every retrieved passage maps back to a citable article:

| Metadata | Example use |
|---|---|
| `article_number`, `article_type` | "Article 5 of the Implementing Regulations" |
| `chapter_number`, `chapter_name` | which chapter the rule sits in |
| `section_number`, `section_name` | finer location inside the chapter |
| `summary` | a short summary shown next to the full text |

The Arabic index in `rag-arabic/app/chroma_db_ar_final` holds **256 articles: 99 from the Law and 157 from the Implementing Regulations**. An English index, also with 256 entries, is in `rag-arabic/app/chroma_db_final`.

## How it works

```mermaid
flowchart LR
    Q[Question<br/>Arabic or English] --> E[OpenAI embeddings]
    E --> R[Chroma similarity search<br/>top 3 articles]
    I[(Pre-built index<br/>one doc per article<br/>+ chapter/section metadata)] --> R
    R --> P[Language-specific prompt<br/>answer only from context,<br/>cite article and chapter]
    P --> L[GPT-4 Turbo]
    L --> A[Answer + cited articles<br/>in Streamlit]
```

- **Retrieval:** LangChain `RetrievalQA` ("stuff" chain) over Chroma, `k = 3`.
- **Prompting:** separate Arabic and English prompts tell the model to answer only from the retrieved articles, to say so when the context isn't enough, and to cite article and chapter numbers.
- **Sources:** each answer shows the retrieved articles with their chapter, section and summary.

## Tech stack

Python · LangChain · OpenAI (GPT-4 Turbo, embeddings) · ChromaDB · Streamlit · Docker · Google Cloud Build and Cloud Run · pytest · GitHub Actions

## Run it locally

```bash
git clone https://github.com/mohammed-elhaj/FinancialRag.git
cd FinancialRag/rag-arabic
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your OpenAI key; RAG_LANGUAGE=ar or en
streamlit run app/streamlit_app.py
```

The indexes are already in the repo, so there's no ingestion step.

## Deploy to Cloud Run

`rag-arabic/cloudbuild.yaml` builds the Docker image, pushes it and deploys it to Cloud Run in `me-west1`. The OpenAI key is read from Secret Manager:

```bash
printf '%s' "$OPENAI_API_KEY" | gcloud secrets create openai-api-key --data-file=-
gcloud builds submit rag-arabic --config rag-arabic/cloudbuild.yaml
```

## Tests

```bash
cd rag-arabic
pip install pytest
pytest -q tests
```

The 12 unit tests check the prompts and their citation instructions, that a pre-built index exists for each language, config validation, how answers and cited sources are returned, and that the system loads the index for the chosen language. They use stand-ins for LangChain and OpenAI, so they need no API keys. GitHub Actions runs them on every push.

## Project structure

```
rag-arabic/
├── app/
│   ├── streamlit_app.py      # UI
│   ├── ui_strings.py         # Arabic / English interface text
│   ├── chroma_db_ar_final/   # Arabic article index
│   └── chroma_db_final/      # English article index
├── src/
│   ├── rag_system.py         # wires the index and QA chain together
│   ├── vector_store.py       # loads the Chroma index for a language
│   ├── qa_chain.py           # RetrievalQA + source formatting
│   ├── templates.py          # prompts and index locations per language
│   └── config.py             # settings from environment variables
├── tests/
├── Dockerfile
└── cloudbuild.yaml
```

## Limitations

- Each question is answered on its own; follow-up questions don't use the earlier conversation.
- The answer language follows `RAG_LANGUAGE` when the app starts; the in-app language switch changes the interface text only.
- Answer quality hasn't been measured on a labelled question set in this prototype.
