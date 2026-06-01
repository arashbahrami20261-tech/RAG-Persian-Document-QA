"""
پروژه ۱: سیستم پرسش و پاسخ هوشمند روی اسناد (RAG)
این پروژه یک نمونه کار کامل برای گیت‌هاب است
"""

import os
from typing import List
import streamlit as st
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

st.set_page_config(page_title="RAG System - Persian Document Q&A", page_icon="📚")

st.title("📚 سیستم پرسش و پاسخ هوشمند روی اسناد")
st.markdown("اسناد خود را آپلود کنید و هر سوالی دارید بپرسید")

# بارگذاری مدل زبان (همان TinyLlama که قبلاً تست کردی)
@st.cache_resource
def load_llm():
    st.info("📥 در حال بارگذاری مدل هوش مصنوعی...")
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0.7,
        do_sample=True
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)
    return llm

# بارگذاری مدل Embedding
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={'device': 'cpu'}
    )

# پردازش اسناد آپلود شده
def process_documents(uploaded_files):
    documents = []
    for uploaded_file in uploaded_files:
        with open(f"/tmp/{uploaded_file.name}", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        if uploaded_file.name.endswith('.pdf'):
            loader = PyPDFLoader(f"/tmp/{uploaded_file.name}")
        else:
            loader = TextLoader(f"/tmp/{uploaded_file.name}")
        
        documents.extend(loader.load())
    
    # تقسیم متن به تکه‌های کوچک
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    
    return chunks

# ساخت وکتور دیتابیس
def create_vectorstore(chunks, embeddings):
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

# رابط کاربری Streamlit
def main():
    # بارگذاری مدل‌ها
    with st.spinner("در حال بارگذاری مدل‌ها... (حدود ۱ دقیقه)"):
        llm = load_llm()
        embeddings = load_embeddings()
    
    # آپلود فایل
    uploaded_files = st.file_uploader(
        "📁 اسناد خود را آپلود کنید (PDF, TXT)",
        type=['pdf', 'txt'],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        if st.button("🔨 پردازش اسناد"):
            with st.spinner("در حال پردازش اسناد..."):
                chunks = process_documents(uploaded_files)
                vectorstore = create_vectorstore(chunks, embeddings)
                st.session_state.vectorstore = vectorstore
                st.success(f"✅ {len(chunks)} تکه متن پردازش شد!")
    
    # پرسش و پاسخ
    if 'vectorstore' in st.session_state:
        st.divider()
        question = st.text_input("💬 سوال خود را بپرسید:")
        
        if question:
            with st.spinner("🤔 در حال فکر کردن..."):
                retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})
                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    chain_type="stuff",
                    retriever=retriever
                )
                answer = qa_chain.invoke(question)
                st.write("### 📝 پاسخ:")
                st.write(answer['result'])
                
                # نمایش منابع
                st.write("### 📖 منابع:")
                docs = retriever.get_relevant_documents(question)
                for i, doc in enumerate(docs[:3]):
                    with st.expander(f"منبع {i+1}"):
                        st.write(doc.page_content[:300] + "...")

if __name__ == "__main__":
    main()
