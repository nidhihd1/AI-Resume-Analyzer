from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

documents = [
    "Nidhi has experience with Python, Java and JavaScript.",
    "HopInHub is a React and Firebase based web application.",
    "Nidhi has worked with Google Maps APIs.",
    "Nidhi has experience with SQL and Firebase Firestore."
]

print("Creating FAISS database...")

vector_db = FAISS.from_texts(
    documents,
    embeddings
)

print("FAISS database created successfully!")


query = "What projects did Nidhi build?"

results = vector_db.similarity_search(
    query,
    k=2
)

print("\nRelevant information:\n")

for result in results:
    print("-", result.page_content)