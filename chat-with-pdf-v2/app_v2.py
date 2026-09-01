import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq

# 2026 Modular Imports for LangChain 1.x
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- 1. PAGE CONFIG & UI SETUP ---
st.set_page_config(page_title="PDF Chat v2", page_icon="🤖", layout="wide")
st.title("🤖 Chat with PDF (Version 2)")
st.markdown("---")

load_dotenv()

# --- 2. THE RAG ENGINE ---
def get_rag_chain(uploaded_file):
    # Save the uploaded file to the local /data folder temporarily
    if not os.path.exists("data"):
        os.makedirs("data")
    
    temp_file_path = os.path.join("data", uploaded_file.name)
    with open(temp_file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Ingestion Pipeline
    loader = PyMuPDFLoader(temp_file_path)
    docs = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Using an In-Memory collection name to keep v2 clean
    vector_db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings,
        collection_name="v2_temp_store"
    )
    
    # LLM Setup (Llama 3.1)
    llm = ChatGroq(model_name="openai/gpt-oss-20b", temperature=0)
    
    prompt = ChatPromptTemplate.from_template("""
    You are a helpful assistant. Answer the question using ONLY the provided context.
    Context: {context}
    Question: {input}
    """)
    
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(vector_db.as_retriever(), combine_docs_chain)

# --- 3. SIDEBAR & STATE MANAGEMENT ---
with st.sidebar:
    st.header("File Upload")
    pdf_file = st.file_uploader("Upload your PDF document", type="pdf")
    
    if st.button("Reset Chat"):
        st.session_state.messages = []
        st.rerun()

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- 4. EXECUTION ---
if pdf_file:
    # Build the chain only once per session
    if "rag_chain" not in st.session_state:
        with st.spinner("Processing PDF... Please wait."):
            st.session_state.rag_chain = get_rag_chain(pdf_file)
            st.success("Indexing Complete!")

    # Display Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Handle New Input
    if user_query := st.chat_input("What would you like to know?"):
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = st.session_state.rag_chain.invoke({"input": user_query})
                full_response = response["answer"]
                st.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
else:
    st.info("👈 Please upload a PDF in the sidebar to begin.")