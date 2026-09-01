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

load_dotenv()

def build_rag_system(pdf_path):
    # 1. Load & Split (Same as before)
    loader = PyMuPDFLoader(pdf_path)
    data = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(data)
    
    # 2. Embeddings (Free & Local)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 3. Vector Store
    vector_db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    # 4. LLM (Groq)
    llm = ChatGroq(model_name="openai/gpt-oss-20b", temperature=0)
    
    # 5. Prompt Design (The 'Brain' instructions)
    prompt = ChatPromptTemplate.from_template("""
    Answer the following question based only on the provided context. 
    If you don't know the answer, say that you don't know.
    
    Context: {context}
    Question: {input}
    """)
    
    # 6. Create the modern Chain (LCEL)
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(vector_db.as_retriever(), document_chain)
    
    return retrieval_chain

if __name__ == "__main__":
    file_path = "data/sample.pdf"
    if os.path.exists(file_path):
        print("System Initialized. Indexing your document...")
        chain = build_rag_system(file_path)
        
        while True:
            user_input = input("\nAsk about the PDF (or 'exit'): ")
            if user_input.lower() == 'exit': break
            
            response = chain.invoke({"input": user_input})
            print(f"\nAI: {response['answer']}")
    else:
        print(f"File not found at {file_path}")