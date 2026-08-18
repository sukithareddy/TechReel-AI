from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

# Load the AI embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Example Reel texts
reel_1 = "Java developer debugging code and dealing with programming errors"
reel_2 = "Software engineer writing code and solving technical problems"
reel_3 = "Gaming setup with a powerful computer and gaming accessories"

# Convert text into embeddings
embedding_1 = model.encode(reel_1)
embedding_2 = model.encode(reel_2)
embedding_3 = model.encode(reel_3)

print("Embedding created successfully!")
print("Embedding size:", len(embedding_1))

# Compare semantic similarity
similarity_1_2 = cos_sim(embedding_1, embedding_2).item()
similarity_1_3 = cos_sim(embedding_1, embedding_3).item()

print("\nSEMANTIC SIMILARITY")
print("=" * 50)

print("Java Reel vs Software Engineer Reel:",
      round(similarity_1_2, 4))

print("Java Reel vs Gaming Reel:",
      round(similarity_1_3, 4))