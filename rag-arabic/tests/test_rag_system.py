"""Unit tests for the procurement-law RAG system. No API keys needed."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import rag_system as rag_module
from src.config import RAGConfig, load_config
from src.qa_chain import QAChainHandler
from src.templates import (TEMPLATES, get_collection_name,
                           get_persist_directory, get_prompt_template)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# --- templates ---------------------------------------------------------------

@pytest.mark.parametrize("lang", ["ar", "en"])
def test_prompt_asks_for_article_citations(lang):
    prompt = get_prompt_template(lang)
    assert set(prompt.input_variables) == {"context", "question"}
    cue = "رقم المادة" if lang == "ar" else "article and chapter numbers"
    assert cue in prompt.template


def test_unsupported_language_is_rejected():
    with pytest.raises(ValueError):
        get_prompt_template("fr")


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_prebuilt_index_exists_for_each_language(lang):
    # The app loads a pre-built Chroma index per language from the repo
    index_dir = PROJECT_ROOT / get_persist_directory(lang)
    assert (index_dir / "chroma.sqlite3").exists()
    assert get_collection_name(lang) == TEMPLATES[lang]["collection_name"]


# --- config ------------------------------------------------------------------

def test_load_config_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        load_config()


def test_load_config_rejects_unknown_language(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("RAG_LANGUAGE", "fr")
    with pytest.raises(ValueError):
        load_config()


def test_load_config_defaults_to_arabic(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.delenv("RAG_LANGUAGE", raising=False)
    assert load_config().lang == "ar"


# --- QA chain ----------------------------------------------------------------

def _doc():
    return SimpleNamespace(
        page_content="نص المادة",
        metadata={"article_number": 5, "chapter_number": 2,
                  "chapter_name": "الفصل", "section_number": 1,
                  "section_name": "القسم", "summary": "ملخص"},
    )


def test_query_before_setup_raises():
    handler = QAChainHandler("test", "gpt-4-turbo-preview", 0.3, lang="ar")
    with pytest.raises(ValueError):
        handler.query("سؤال")


@pytest.mark.parametrize("lang,cue", [("ar", "المادة 5"), ("en", "Article 5")])
def test_query_returns_answer_and_cited_sources(lang, cue):
    handler = QAChainHandler("test", "gpt-4-turbo-preview", 0.3, lang=lang)
    # RetrievalQA puts the answer under "result"
    handler.qa_chain = lambda inputs: {"result": "the answer",
                                       "source_documents": [_doc()]}

    response = handler.query("question")

    assert response["answer"] == "the answer"
    assert len(response["source_documents"]) == 1
    assert cue in response["formatted_sources"][0]


# --- wiring ------------------------------------------------------------------

def test_system_uses_language_specific_index(monkeypatch):
    calls = {}

    class FakeVectorStore:
        def __init__(self, **kwargs):
            calls["vector"] = kwargs

        def get_vectorstore(self):
            return "store"

    class FakeQA:
        def __init__(self, **kwargs):
            calls["qa"] = kwargs

        def setup_chain(self, store):
            calls["store"] = store

        def query(self, question):
            return {"answer": question}

    monkeypatch.setattr(rag_module, "VectorStoreHandler", FakeVectorStore)
    monkeypatch.setattr(rag_module, "QAChainHandler", FakeQA)

    system = rag_module.ArabicRAGSystem(RAGConfig(openai_api_key="test", lang="en"))

    assert calls["vector"]["lang"] == "en"
    assert calls["vector"]["persist_directory"] == get_persist_directory("en")
    assert calls["qa"]["lang"] == "en"
    assert calls["store"] == "store"
    # The Streamlit app passes chat history as a second argument
    assert system.query("hi", [("q", "a")]) == {"answer": "hi"}
