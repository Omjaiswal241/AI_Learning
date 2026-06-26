from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

text = "Eiffel Tower is in Paris"
embedding = model.encode(text)

print("Vector length:", len(embedding))
print("Embedding:", embedding)