import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate

# 1. Konfigurasi Model
print("Memuat AI dan Database...")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = OllamaLLM(model="llama3", temperature=0.1)

# 2. Cek atau Buat Database Vektor
pdf_path = "sample_paper.pdf"
persist_dir = "./chroma_db"

# Kita buat agar AI tidak perlu membaca ulang PDF dari nol setiap kali skrip dijalankan
if not os.path.exists(persist_dir):
    print(f"Membaca file {pdf_path} untuk pertama kalinya...")
    loader = PyMuPDFLoader(pdf_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)
    
    vector_store = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings,
        persist_directory=persist_dir
    )
    print("Database berhasil dibuat!")
else:
    print("Database sudah ada, memuat dokumen tersimpan...")
    vector_store = Chroma(persist_directory=persist_dir, embedding_function=embeddings)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# Template Instruksi
template = """Kamu adalah asisten riset. Jawab pertanyaan HANYA berdasarkan konteks dokumen berikut.
Jika tidak tahu atau tidak ada di teks, bilang saja tidak ada di dokumen.

Konteks:
{context}

Pertanyaan: {question}
Jawaban:"""
prompt = PromptTemplate.from_template(template)

# 3. INTERACTIVE CHAT LOOP
print("\n" + "="*50)
print("🤖 AI Research Assistant Siap!")
print("Ketik 'exit' atau 'keluar' untuk berhenti.")
print("="*50 + "\n")

while True:
    user_input = input("Input your Question: ")
    
    if user_input.lower() in ['exit', 'keluar', 'quit']:
        print("AI 🤖 : Sampai jumpa! Selamat melanjutkan riset.")
        break
        
    if not user_input.strip():
        continue

    print("AI 🤖 : Sedang mencari dan berpikir...")
    
    # 1. Cari bagian PDF yang relevan
    docs = retriever.invoke(user_input)
    
    # 2. Ekstrak teks dan nomor halamannya
    context_text = "\n\n".join([doc.page_content for doc in docs])
    
    # Halaman di PyMuPDF dimulai dari 0, jadi kita tambah 1
    pages = list(set([doc.metadata.get('page', 0) + 1 for doc in docs]))
    pages.sort()
    
    # 3. Minta AI menjawab
    final_prompt = prompt.format(context=context_text, question=user_input)
    jawaban = llm.invoke(final_prompt)
    
    # 4. Tampilkan hasil
    print(f"\nJawaban:\n{jawaban}")
    print(f"\n[Sumber: Diambil dari Halaman {pages}]\n")
    print("-" * 50)