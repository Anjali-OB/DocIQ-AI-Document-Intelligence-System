from langchain_community.document_loaders import PyPDFLoader
import tempfile

from langchain_community.document_loaders import PyPDFLoader

def load_pdf(uploaded_file):
    import tempfile
    from langchain_community.document_loaders import PyPDFLoader

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        file_path = tmp.name

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    print("DEBUG: Documents loaded:", len(documents))

    text = [doc.page_content for doc in documents]

    print("DEBUG: Raw text:", text[:2])  # check first 2 pages

    return text