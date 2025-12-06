import os
import sys
import hashlib
import textwrap
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from pypdf import PdfReader

DOC_FOLDER = "docs/"
VECTOR_DIR = "vectorstore"

load_dotenv()


# -------------------------------
# DOCUMENT LOADER
# -------------------------------
class DocumentLoader:
    """Load text, md, and PDF files from a folder."""

    def __init__(self, folder_path):
        self.folder_path = folder_path

    def load_documents(self):
        docs = []

        print("load and read from:", self.folder_path)

        for file in os.listdir(self.folder_path):
            path = os.path.join(self.folder_path, file)
            print(" -", file)

            if file.endswith(".txt") or file.endswith(".md"):
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
                docs.append(Document(page_content=text, metadata={"source": file}))

            elif file.endswith(".pdf"):
                reader = PdfReader(path)
                text = ""
                for page in reader.pages:
                    page_text = page.extract_text() or ""
                    text += page_text + "\n"
                docs.append(Document(page_content=text, metadata={"source": file}))

        return docs


# -------------------------------
# TEXT SPLITTER
# -------------------------------
class TextChunker:
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk(self, docs):
        return self.splitter.split_documents(docs)


# -------------------------------
# RAG PIPELINE
# -------------------------------
class RAGPipeline:
    def __init__(self, folder_path):
        print("Initializing RAG Pipeline...")
        self.folder_path = folder_path

        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.db = None
        
        self.llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model=os.getenv("MODEL_NAME", "mixtral-8x7b-32768"),
            temperature=0,
        )

        os.makedirs(VECTOR_DIR, exist_ok=True)

    # -------------------------------
    # CHECKSUM HELPERS
    # -------------------------------
    def calculate_checksum(self):
        sha = hashlib.sha256()

        for file in sorted(os.listdir(self.folder_path)):
            path = os.path.join(self.folder_path, file)
            if os.path.isfile(path):
                sha.update(file.encode())
                with open(path, "rb") as f:
                    sha.update(f.read())

        return sha.hexdigest()

    def read_checksum(self):
        checksum_path = os.path.join(VECTOR_DIR, "checksum.txt")
        if not os.path.exists(checksum_path):
            return None

        with open(checksum_path, "r") as f:
            return f.read().strip()

    def write_checksum(self, checksum):
        with open(os.path.join(VECTOR_DIR, "checksum.txt"), "w") as f:
            f.write(checksum)

    # -------------------------------
    # INDEX REBUILD
    # -------------------------------
    def rebuild_index(self, new_checksum):
        print("Rebuilding vectorstore index...")

        loader = DocumentLoader(self.folder_path)
        docs = loader.load_documents()

        chunker = TextChunker()
        chunks = chunker.chunk(docs)

        print(f"Total chunks: {len(chunks)}")

        self.db = FAISS.from_documents(chunks, self.embeddings)
        self.db.save_local(VECTOR_DIR)

        # Save checksum after building
        self.write_checksum(new_checksum)

        print("Saved new FAISS index and checksum.")

    # -------------------------------
    # MAIN BUILD LOGIC
    # -------------------------------
    def build(self):
        print("Checking vectorstore...")

        new_checksum = self.calculate_checksum()
        old_checksum = self.read_checksum()

        index_faiss = os.path.join(VECTOR_DIR, "index.faiss")
        index_pkl = os.path.join(VECTOR_DIR, "index.pkl")
        index_exists = os.path.exists(index_faiss) and os.path.exists(index_pkl)

        # CASE 1 → no index + no checksum
        if not index_exists and old_checksum is None:
            print("Fresh start — No index found.")
            return self.rebuild_index(new_checksum)

        # CASE 2 → index exists but checksum missing
        if index_exists and old_checksum is None:
            print("Index exists but checksum missing. Rebuilding...")
            return self.rebuild_index(new_checksum)

        # CASE 3 → checksum mismatch
        if old_checksum != new_checksum:
            print("Documents changed → Rebuilding vectorstore...")
            return self.rebuild_index(new_checksum)

        # CASE 4 → load cache
        print("No changes detected. Loading cached FAISS index...")
        self.db = FAISS.load_local(VECTOR_DIR, self.embeddings, allow_dangerous_deserialization=True)
        print("Loaded FAISS index.")

    # -------------------------------
    # QUERY
    # -------------------------------
    def query(self, question, top_k=3):
        if self.db is None:
            raise ValueError("RAG not built. Call build() first!")

        results = self.db.similarity_search(question, k=top_k)
        context = "\n\n".join(r.page_content for r in results)

        prompt = textwrap.dedent(f"""
        You are a helpful assistant. Use ONLY the context below to answer.
        Context:
        {context}

        Question: {question}
        If not answerable from context, say: "Not found in documents."
        """)

        response = self.llm.invoke(prompt)
        return response.content

# -------------------------------
# MAIN EXECUTION
# -------------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python3 main.py \"your question\"")
        return

    question = sys.argv[1]
    rag = RAGPipeline(DOC_FOLDER)
    rag.build()
    print("\nQuery:", question)
    answer = rag.query(question)

    print("\nAnswer:\n", answer)

if __name__ == "__main__":
    main()
