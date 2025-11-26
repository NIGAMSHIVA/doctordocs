from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
import os

# ---------------------------------------
# Embedding Wrapper (Fixes your error)
# ---------------------------------------
class STEmbeddingWrapper:
    def __init__(self):
        print(" Loading sentence-transformers model...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()

    def embed_query(self, text):
        return self.model.encode([text])[0].tolist()


embedding_function = STEmbeddingWrapper()

# ---------------------------------------
# Sample documents
# ---------------------------------------
texts = [
    "Groq provides ultra-fast inference for Llama models.",
    "ChromaDB is a vector store used to index embeddings.",
    "RAG retrieves context before answering a query.",
    "SHiva is hero"
]

docs = [Document(page_content=t) for t in texts]

# ---------------------------------------
# Create Chroma DB
# ---------------------------------------
print(" Initializing Chroma vector DB...")

os.makedirs("chroma_db", exist_ok=True)

vector_db = Chroma(
    collection_name="offline_rag",
    embedding_function=embedding_function,
    persist_directory="chroma_db"
)

# ---------------------------------------
# Add texts
# ---------------------------------------
print(" Adding texts to ChromaDB...")
vector_db.add_texts([d.page_content for d in docs])

# ---------------------------------------
# Retriever
# ---------------------------------------
retriever = vector_db.as_retriever(search_kwargs={"k": 1})

# ---------------------------------------
# Offline Answer Generator
# ---------------------------------------
def local_llm(query, docs):
    answer = " **Offline RAG Answer**\n"
    answer += f"**Question:** {query}\n\n"
    answer += "**Retrieved Context:**\n"
    for d in docs:
        answer += f"- {d.page_content}\n"
    answer += "\n**Response:**\n"
    answer += docs[0].page_content
    return answer

# ---------------------------------------
# RAG Pipeline
# ---------------------------------------
def rag(query):
    print("\n Retrieving...")
    results = retriever.invoke(query)
    print(" Generating answer...")
    return local_llm(query, results)

# ---------------------------------------
# Test
# ---------------------------------------
if __name__ == "__main__":
    print("Offline RAG console. Type 'exit' to quit.\n")

    while True:
        query = input("You: ")

        if query.lower() in ("exit", "quit"):
            break

        # 1️⃣ Get RAG output
        output = rag(query)

        print("\n" + "-" * 60)
        print(output)
        print("-" * 60 + "\n")

        # 2️⃣ Save conversation as memory
        convo_doc = Document(
            page_content=f"User asked: {query}\nAssistant answered: {output}"
        )

        vector_db.add_texts([convo_doc.page_content])
        vector_db.persist()
