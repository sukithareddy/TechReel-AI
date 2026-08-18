import json
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

# Load the AI embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load Reel data
with open("data/reels.json", "r", encoding="utf-8") as file:
    reels = json.load(file)

# Technology interest concepts
interest_concepts = {
    "Software Engineering": "software development, software engineers, programming careers, building software applications",
    "Programming": "writing code, programming languages, coding and software development",
    "DSA": "data structures, algorithms, problem solving and coding interview questions",
    "Coding Interviews": "technical interviews, coding interviews, programming interview preparation",
    "AI": "artificial intelligence, machine learning, generative AI and AI applications",
    "Cloud": "cloud computing, AWS, Azure, Google Cloud and cloud infrastructure",
    "Cybersecurity": "cybersecurity, ethical hacking, network security and protecting computer systems",
    "Hardware": "computers, laptops, processors, GPUs and technology hardware",
    "Career": "technology careers, software engineering jobs, professional growth and career development"
}

# Create embeddings for the interest concepts
interest_embeddings = {}

for interest, description in interest_concepts.items():
    interest_embeddings[interest] = model.encode(description)

print("AI Interest Detection Started")
print("=" * 50)

# Analyze every Reel
for reel in reels:

    reel_text = reel["title"] + ". " + reel["description"]

    reel_embedding = model.encode(reel_text)

    scores = []

    for interest, interest_embedding in interest_embeddings.items():

        similarity = cos_sim(
            reel_embedding,
            interest_embedding
        ).item()

        scores.append((interest, similarity))

    # Sort interests by semantic similarity
    scores.sort(
        key=lambda x: x[1],
        reverse=True
    )

    print("\nReel:", reel["id"])
    print("Title:", reel["title"])

    print("AI detected interests:")

    for interest, score in scores[:3]:
        print(
            " ",
            interest,
            "->",
            round(score, 4)
        )