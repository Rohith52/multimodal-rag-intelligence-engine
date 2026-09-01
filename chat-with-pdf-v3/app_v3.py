import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

st.set_page_config(page_title="Ultra RAG v3", layout="wide")
st.title("📚 Multimodal Multi-PDF Expert")
load_dotenv()

def process_multiple_pdfs(uploaded_files):
    all_docs = []
    for uploaded_file in uploaded_files:
        # Save temp file
        temp_path = os.path.join("data", uploaded_file.name)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Load with Metadata (Source Tracking)
        loader = PyMuPDFLoader(temp_path)
        docs = loader.load()
        
        # Add the filename to metadata explicitly for tracking
        for doc in docs:
            doc.metadata["source_file"] = uploaded_file.name
        
        all_docs.extend(docs)

    # Advanced Splitting
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    chunks = splitter.split_documents(all_docs)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = Chroma.from_documents(chunks, embeddings, collection_name="ultra_rag")
    
    llm = ChatGroq(model_name="openai/gpt-oss-20b", temperature=0)
    
    # Prompt that forces Source Citation
    prompt = ChatPromptTemplate.from_template("""
    Answer the question strictly using the context. 
    At the end of your answer, list the specific Source File and Page Number used.
    
    Context: {context}
    Question: {input}
    """)
    
    combine_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(vector_db.as_retriever(search_kwargs={"k": 5}), combine_chain)

# --- UI LOGIC ---
with st.sidebar:
    st.header("Upload Center")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Reset System"):
        st.session_state.clear()
        st.rerun()

if files:
    if "ultra_chain" not in st.session_state:
        with st.spinner(f"Indexing {len(files)} files..."):
            st.session_state.ultra_chain = process_multiple_pdfs(files)
            st.success("All documents indexed with metadata!")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if query := st.chat_input("Ask about your documents..."):
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"): st.markdown(query)

        with st.chat_message("assistant"):
            # The 'context' returned now includes metadata for source tracking
            res = st.session_state.ultra_chain.invoke({"input": query})
            
            # Extract and display the answer
            st.markdown(res["answer"])
            st.session_state.chat_history.append({"role": "assistant", "content": res["answer"]})