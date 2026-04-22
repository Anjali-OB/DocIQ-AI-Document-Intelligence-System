from langchain_community.vectorstores import FAISS

def create_vector_store(chunks, embeddings):

    print("DEBUG: Number of chunks:", len(chunks))   # ✅ Step 1

    if len(chunks) == 0:
        raise ValueError("No chunks found. Check document loading!")

    texts = [doc.page_content for doc in chunks]

    print("DEBUG: Sample text:", texts[:2])  # ✅ Step 2

    emb = embeddings.embed_documents(texts)

    print("DEBUG: Embeddings length:", len(emb))   # ✅ Step 3
    print("DEBUG: Embedding vector size:", len(emb[0]) if emb else "EMPTY")  # ✅ Step 4

    if len(emb) == 0:
        raise ValueError("Embeddings are empty!")

    db = FAISS.from_documents(chunks, embeddings)

    return db