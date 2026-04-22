# Load environment variables (optional but good practice)
from dotenv import load_dotenv
load_dotenv()

# Import all modules
from utils.pdf_loader import load_pdf
from utils.text_splitter import split_text
from utils.embeddings import get_embeddings
from utils.vector_store import create_vector_store
from utils.llm import load_llm

import utils.pdf_loader
print(dir(utils.pdf_loader))

# Step 1: Load PDF
docs = load_pdf("data/sample.pdf")

# Step 2: Split text into chunks
chunks = split_text(docs)

print("Total chunks created:", len(chunks))

# Step 3: Create embeddings
embeddings = get_embeddings()

# Step 4: Create vector database (VERY IMPORTANT)
db = create_vector_store(chunks, embeddings)

print("Vector store created successfully")

# Step 5: Load LLM
llm = load_llm()

# Step 6: Ask query
query = "What is the main topic of this document?"

# Step 7: Retrieve similar chunks
results = db.similarity_search(query)

# Step 8: Extract context
context = results[0].page_content

# Step 9: Create prompt
prompt = f"""
Context:
{context}

Question: {query}

Answer:
"""

# Step 10: Generate answer
tokenizer, model = load_llm()

inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
outputs = model.generate(**inputs, max_new_tokens=200)

answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("\nFinal Answer:\n")
print(answer)