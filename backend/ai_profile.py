import json
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
from interest_hierarchy import calculate_broad_interest

# Load AI embedding model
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

# Create embeddings for interest concepts
interest_embeddings = {}

for interest, description in interest_concepts.items():
    interest_embeddings[interest] = model.encode(description)

# Store combined interest scores
interest_scores = {}

print("AI-POWERED INTEREST PROFILE")
print("=" * 50)

# Analyze each Reel
for reel in reels:

    # Combine title and description
    reel_text = reel["title"] + ". " + reel["description"]

    # Convert Reel meaning into embedding
    reel_embedding = model.encode(reel_text)

    # Calculate engagement
    watch_score = reel["watch_percentage"] * 0.6
    like_score = 20 if reel["liked"] else 0
    save_score = 20 if reel["saved"] else 0

    engagement_score = watch_score + like_score + save_score

    print("\nReel:", reel["id"])
    print("Engagement:", round(engagement_score, 2))

    # Compare Reel with every interest
    for interest, interest_embedding in interest_embeddings.items():

        similarity = cos_sim(
            reel_embedding,
            interest_embedding
        ).item()

        # Combine semantic similarity with engagement
        combined_score = similarity * engagement_score

        # Add contribution to overall profile
        if interest not in interest_scores:
            interest_scores[interest] = 0

        interest_scores[interest] += combined_score


# Sort interests
sorted_interests = sorted(
    interest_scores.items(),
    key=lambda x: x[1],
    reverse=True
)

print("\n")
print("OVERALL AI INTEREST PROFILE")
print("=" * 50)

for interest, score in sorted_interests:
    print(
        interest,
        "->",
        round(score, 2)
    )


# Calculate broader interests
broad_interests = calculate_broad_interest(interest_scores)

print("\n")
print("BROAD INTEREST PROFILE")
print("=" * 50)

for interest, score in broad_interests:
    print(
        interest,
        "->",
        round(score, 2)
    )


# Find strongest underlying broad interest
main_interest, main_score = broad_interests[0]

print("\n")
print("MAIN UNDERLYING INTEREST")
print("=" * 50)
print("Interest:", main_interest)
print("Score:", round(main_score, 2))