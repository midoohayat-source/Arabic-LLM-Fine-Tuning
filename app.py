import streamlit as st
import torch
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
import tempfile
import os

# Setup the page
st.set_page_config(page_title="Arabic Document Analyzer", page_icon="📄")
st.title("📄 Arabic Document Analyzer AI")
st.write("Upload an Arabic PDF and ask questions about it!")

# 1. Load the Embedding Model (Converts text to vectors)
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-base")

# 2. Load the LLM (Using Ollama)
@st.cache_resource
def get_llm():
    return Ollama(model="qwen2.5:14b")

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
        loader = PyMuPDFLoader(tmp_file_path)
        documents = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        texts = text_splitter.split_documents(documents)
        
        # Create the vector database
        db = Chroma.from_documents(texts, embeddings)
        
        # Setup the Retriever
        retriever = db.as_retriever()
        
        # Setup the Prompt Template
        template = """أنت مساعد ذكي ومفيد. استخدم السياق التالي للإجابة على السؤال باللغة العربية فقط. 
        أجب بشكل مباشر ومختصر. إذا لم تكن تعرف الإجابة، قل "لا أعرف".
        
        السياق: {context}
        
        السؤال: {question}
        
        الإجابة:"""
        
        QA_CHAIN_PROMPT = PromptTemplate(
            input_variables=["context", "question"], 
            template=template
        )

        # Setup the QA Chain (INI YANG TADI HILANG)
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=False,
            chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
        )
    
    # Tampilkan pesan sukses
    st.success("PDF Processed! You can now ask questions.")
    
    # Chat Input (KOTAK PERTANYAAN)
    query = st.text_input("Ask a question in Arabic:")
    
    if query:
        with st.spinner("Thinking..."):
            # Panggil AI-nya
            response = qa_chain.invoke({"query": query})
            
            st.write("### Answer:")
            st.write(response["result"].strip())

    # Clean up temporary file
    os.unlink(tmp_file_path)