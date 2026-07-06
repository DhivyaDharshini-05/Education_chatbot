import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(page_title="EduBot", layout="wide")
st.title("📚 EduBot - Your AI Tutor")
st.caption("Ask anything - I can answer using my knowledge + your study materials")

# API Key
groq_api_key = os.getenv("GROQ_API_KEY") or st.sidebar.text_input(
    "Enter Groq API Key", type="password"
)

# ==================== OPTIONAL RAG (PDFs) ====================
@st.cache_resource
def load_vectorstore():
    try:
        loader = PyPDFDirectoryLoader("data")
        documents = loader.load()
        if not documents:
            return None
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        texts = text_splitter.split_documents(documents)
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = Chroma.from_documents(texts, embeddings, persist_directory="./chroma_db")
        return vectorstore
    except:
        return None

vectorstore = load_vectorstore()
retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) if vectorstore else None

# ==================== LLM ====================
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.3-70b-versatile",   # Updated model
    temperature=0.3
)

# Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_input := st.chat_input("Ask any question..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = ""

            # Try using PDFs first if available
            if retriever:
                docs = retriever.invoke(user_input)
                context = "\n\n".join([doc.page_content for doc in docs])
                
                prompt = f"""You are a helpful education tutor.
                Use the context below if relevant. Otherwise use your own knowledge.
                
                Context: {context}
                
                Question: {user_input}
                Answer in a clear and friendly way:"""
            else:
                prompt = f"You are a helpful and friendly AI Tutor. Answer this question clearly:\n\n{user_input}"

            response = llm.invoke(prompt)
            answer = response.content
            
            st.markdown(answer)
    
    st.session_state.messages.append({"role": "assistant", "content": answer})