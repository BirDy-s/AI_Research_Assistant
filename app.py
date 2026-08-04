import streamlit as st
import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate

st.set_page_config(page_title="Personal Research Assistant", layout="wide")

# CACHE MODEL AGAR TIDAK LOAD BERULANG KALI
@st.cache_resource
def load_rag_engine():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    llm = OllamaLLM(model="llama3", temperature=0.1)
    
    persist_dir = "./chroma_db"
    if os.path.exists(persist_dir):
        vector_store = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
        return vector_store.as_retriever(search_kwargs={"k": 3}), llm
    return None, None

retriever, llm = load_rag_engine()

# Template Prompt
template = """Kamu adalah asisten riset. Jawab pertanyaan HANYA berdasarkan konteks dokumen berikut.
Jika tidak tahu, katakan tidak ada di dokumen.

Konteks:
{context}

Pertanyaan: {question}
Jawaban:"""
prompt_template = PromptTemplate.from_template(template)

# UI STREAMLIT
st.title("🤖 Personal Research Assistant")

tab1, tab2 = st.tabs(["📚 Chat with Paper", "📝 IEEE Citation Formatter"])

with tab1:
    st.header("Tanya Jawab Dokumen Lokal")
    
    if retriever is None:
        st.warning("Database belum ditemukan. Pastikan file PDF sudah diproses menggunakan skrip `rag_core.py` sebelumnya.")
    else:
        user_query = st.text_input("Ajukan pertanyaan seputar dokumen:")
        
        if st.button("Tanya AI") and user_query:
            with st.spinner("Sedang mencari jawaban..."):
                docs = retriever.invoke(user_query)
                context_text = "\n\n".join([doc.page_content for doc in docs])
                pages = sorted(list(set([doc.metadata.get('page', 0) + 1 for doc in docs])))
                
                final_prompt = prompt_template.format(context=context_text, question=user_query)
                jawaban = llm.invoke(final_prompt)
                
                st.markdown("### Jawaban:")
                st.write(jawaban)
                st.caption(f"Sumber: Diambil dari Halaman {pages}")

with tab2:
    st.header("Format Sitasi IEEE Otomatis")
    st.markdown("Otomatis menyesuaikan aturan: **Jika jumlah penulis < 6, semua nama ditampilkan.**")
    
    input_authors = st.text_input("Masukkan nama penulis (pisahkan dengan koma):", placeholder="Contoh: G. Krisyanto, D. Andrean, A. Smith")
    title = st.text_input("Judul Paper:")
    journal = st.text_input("Nama Jurnal / Konferensi:")
    year = st.text_input("Tahun:")
    
    if st.button("Generate IEEE Citation"):
        authors_list = [a.strip() for a in input_authors.split(",") if a.strip()]
        
        if not authors_list:
            st.error("Nama penulis tidak boleh kosong.")
        else:
            # Logika aturan penulis
            if len(authors_list) < 6:
                if len(authors_list) == 1:
                    formatted_authors = authors_list[0]
                elif len(authors_list) == 2:
                    formatted_authors = f"{authors_list[0]} and {authors_list[1]}"
                else:
                    formatted_authors = ", ".join(authors_list[:-1]) + f", and {authors_list[-1]}"
            else:
                formatted_authors = f"{authors_list[0]} et al."
                
            citation = f"{formatted_authors}, \"{title},\" *{journal}*, {year}."
            
            st.success("Sitasi Berhasil Dibuat:")
            st.markdown(citation)