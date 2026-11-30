import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
import tempfile
import os

# Setup the page
st.set_page_config(page_title="Arabic Document Analyzer", page_icon="📄")
st.title("📄 Arabic Document Analyzer AI")
st.write("Upload an Arabic PDF and ask questions about it!")

# 1. Load the Embedding Model (Converts text to vectors)
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# 2. Load the LLM (Using a fast, standard instruction model for the demo)
@st.cache_resource
def get_llm():
    # We use a text-generation pipeline for the RAG chain
    pipe = pipeline("text-generation", model="Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens=256, device="cuda")
    return HuggingFacePipeline(pipeline=pipe)

embeddings = get_embeddings()
llm = get_llm()

# 3. File Uploader
uploaded_file = st.file_uploader("Choose an Arabic PDF file", type="pdf")

if uploaded_file is not None:
    # Save the uploaded file to a temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    # Load and split the PDF
    with st.spinner("Processing PDF..."):
        loader = PyPDFLoader(tmp_file_path)
        documents = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        texts = text_splitter.split_documents(documents)
        
        # Create the vector database
        db = Chroma.from_documents(texts, embeddings)
        
        # Setup the Retriever
        retriever = db.as_retriever()
        
        # Setup the QA Chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=False
        )
    
    st.success("PDF Processed! You can now ask questions.")
    
    # Chat Input
    query = st.text_input("Ask a question in Arabic:")
    
    if query:
        with st.spinner("Thinking..."):
            # Prompt the AI
            prompt = f"أجب على السؤال التالي بناءً على النص المرفق. السؤال: {query}\nالإجابة:"
            response = qa_chain.invoke({"query": prompt})
            
            st.write("### Answer:")
            st.write(response["result"].replace(prompt, "").strip())

    # Clean up
    os.unlink(tmp_file_path)