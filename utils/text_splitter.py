from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_text(texts):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(" ".join(texts))

    print("DEBUG: Chunks created:", len(chunks))

    return chunks