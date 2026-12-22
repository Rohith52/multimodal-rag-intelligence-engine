# Multimodal RAG Intelligence Engine

I built this to ask questions across a bunch of PDFs at once and actually see where the answer came from.

Normal search just gives you pages. I wanted answers, but with the source file and page number attached so I could check them myself. That citation part is the main thing I cared about here.

## How it works

1. You upload PDFs in the Streamlit sidebar.
2. PyMuPDF reads each page and keeps the page number and file name as metadata.
3. The text gets split into chunks (1,200 characters, 200 overlap).
4. Hugging Face embeddings (`all-MiniLM-L6-v2`) turn the chunks into vectors, stored in ChromaDB.
5. When you ask a question, it pulls the 5 closest chunks and sends them to the LLM (Groq, `gpt-oss-20b`, temperature 0).
6. The prompt forces the model to answer only from that context and list the source file and page at the end.

```mermaid
flowchart LR
    A[Upload PDFs] --> B[PyMuPDF<br/>page + file metadata]
    B --> C[Text splitting]
    C --> D[Embeddings]
    D --> E[(ChromaDB)]
    F[Your question] --> G[Top 5 chunks]
    E --> G
    G --> H[Groq LLM]
    H --> I[Answer + source and page]
```

## Versions in this repo

- `chat-with-pdf-v1/` — first version, basic chat with one PDF
- `chat-with-pdf-v2/` — cleaner retrieval and UI
- `chat-with-pdf-v3/` — multiple PDFs, source tracking, citations. This is the one to run.

## Try it yourself

```bash
git clone https://github.com/Rohith52/multimodal-rag-intelligence-engine.git
cd multimodal-rag-intelligence-engine
pip install -r requirements.txt
```

You need a Groq API key. Put it in a `.env` file:

```text
GROQ_API_KEY=your_key_here
```

Then run:

```bash
streamlit run chat-with-pdf-v3/app_v3.py
```

Upload a few PDFs, wait for indexing to finish, and start asking questions. Try asking something that is only in one of the files and check if the citation points to the right page.

## What I would improve next

- Right now it re-indexes every session. Saving the index would make repeat use much faster.
- Search is vector-only. Adding keyword search and reranking should help with exact terms like names and IDs.
- Tables and images in PDFs are not handled well yet. That is the next real step for the "multimodal" part.
- I want a small test set of questions with known answers so I can measure retrieval quality instead of guessing.
