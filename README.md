# Multimodal RAG Intelligence Engine

Ask questions across multiple PDFs and get answers grounded in the source documents, with the source file and page cited.

**Problem:** Important information is buried across long PDFs. Keyword search finds pages, not answers, and generic chatbots answer without showing where the answer came from.

## How it works

```mermaid
flowchart LR
    A[Upload PDFs] --> B[PyMuPDF extraction<br/>with page metadata]
    B --> C[Recursive text splitting<br/>1,200 chars, 200 overlap]
    C --> D[Hugging Face embeddings<br/>all-MiniLM-L6-v2]
    D --> E[(ChromaDB<br/>vector store)]
    F[User question] --> G[Retriever, top 5 chunks]
    E --> G
    G --> H[Groq LLM<br/>gpt-oss-20b, temperature 0]
    H --> I[Answer with<br/>source file + page citation]
```

## Features

- Multi-PDF ingestion in one session
- Page-level metadata and source tracking on every chunk
- Semantic search with Hugging Face embeddings and ChromaDB
- Retrieval-augmented generation with LangChain
- Prompt-enforced citations: every answer lists the source file and page used
- Streamlit chat UI with session history and reset

## Tech stack

| Layer | Tools |
|---|---|
| UI | Streamlit |
| Document parsing | PyMuPDF |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| Embeddings | Hugging Face `all-MiniLM-L6-v2` |
| Vector store | ChromaDB |
| LLM | Groq `openai/gpt-oss-20b` |
| Orchestration | LangChain retrieval chains |

## Versions

- `chat-with-pdf-v1/` — first working chat-with-PDF prototype
- `chat-with-pdf-v2/` — improved retrieval and UI
- `chat-with-pdf-v3/` — multi-PDF support, metadata source tracking, and enforced citations

## Run it

```bash
git clone https://github.com/Rohith52/multimodal-rag-intelligence-engine.git
cd multimodal-rag-intelligence-engine
pip install -r requirements.txt
```

Create a `.env` file with your Groq API key:

```text
GROQ_API_KEY=your_key_here
```

Then start the app:

```bash
streamlit run chat-with-pdf-v3/app_v3.py
```

Upload one or more PDFs in the sidebar, wait for indexing, and ask questions in the chat.

## Next improvements

- Hybrid search (vector + BM25) with reranking
- Retrieval evaluation with a labeled question set
- Persistent index so documents do not need re-embedding each session
- Table and image extraction for truly multimodal documents
