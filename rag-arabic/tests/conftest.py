"""Test setup that works with or without the LLM packages installed.

When LangChain, OpenAI or Chroma aren't installed (as in CI), small stand-in
modules are registered so the project's own logic can be imported and tested
without network access or API keys. When the real packages are installed, they
are used instead.
"""
import importlib
import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class _PromptTemplate:
    def __init__(self, template, input_variables):
        self.template = template
        self.input_variables = input_variables


class _Placeholder:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


class _RetrievalQA:
    @classmethod
    def from_chain_type(cls, **kwargs):
        return _Placeholder(**kwargs)


def _stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module
    parent, _, child = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], child, module)
    return module


def _ensure(name, **attrs):
    try:
        importlib.import_module(name)
    except ImportError:
        parent = name.rpartition(".")[0]
        if parent and parent not in sys.modules:
            _ensure(parent)
        _stub(name, **attrs)


_ensure("langchain.prompts", PromptTemplate=_PromptTemplate)
_ensure("langchain.chains", RetrievalQA=_RetrievalQA)
_ensure("langchain.text_splitter", RecursiveCharacterTextSplitter=_Placeholder)
_ensure("langchain_openai", ChatOpenAI=_Placeholder, OpenAIEmbeddings=_Placeholder)
_ensure("langchain_community.vectorstores", Chroma=_Placeholder)
_ensure("chromadb")
_ensure("docx", Document=_Placeholder)
