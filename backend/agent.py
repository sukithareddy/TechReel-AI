import json

from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

# Load AI model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load student's Reel history
with open("data/reels.json", "r", encoding="utf-8") as file:
    reels = json.load(file)

# Load technology Reel candidates
with open("data/recommendations.json", "r", encoding="utf-8") as file:
    recommendations = json.load(file)

print("TECHREEL AI AGENT")
print("=" * 50)

print("Student Reels:", len(reels))
print("Recommendation Candidates:", len(recommendations))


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


# Calculate AI interest scores
interest_scores = {}

for reel in reels:

    reel_text = reel["title"] + ". " + reel["description"]

    reel_embedding = model.encode(reel_text)

    # Calculate user engagement
    watch_score = reel["watch_percentage"] * 0.6
    like_score = 20 if reel["liked"] else 0
    save_score = 20 if reel["saved"] else 0

    engagement_score = watch_score + like_score + save_score

    # Compare Reel with each interest
    for interest, interest_embedding in interest_embeddings.items():

        similarity = cos_sim(
            reel_embedding,
            interest_embedding
        ).item()

        combined_score = similarity * engagement_score

        if interest not in interest_scores:
            interest_scores[interest] = 0

        interest_scores[interest] += combined_score


# Display AI interest profile
sorted_interests = sorted(
    interest_scores.items(),
    key=lambda x: x[1],
    reverse=True
)

print("\nAI INTEREST PROFILE")
print("=" * 50)

for interest, score in sorted_interests:
    print(
        interest,
        "->",
        round(score, 2)
    )


# Group related interests into broader domains

interest_hierarchy = {
    "Software Engineering": [
        "Programming",
        "DSA",
        "Coding Interviews",
        "Career"
    ],
    "AI": [
        "AI"
    ],
    "Cloud": [
        "Cloud"
    ],
    "Hardware": [
        "Hardware"
    ],
    "Cybersecurity": [
        "Cybersecurity"
    ]
}

broad_scores = {}

for broad_interest, related_interests in interest_hierarchy.items():

    total_score = 0

    for interest in related_interests:

        if interest in interest_scores:
            total_score += interest_scores[interest]

    if broad_interest in interest_scores:
        total_score += interest_scores[broad_interest]

    broad_scores[broad_interest] = total_score


# Sort broader interests
sorted_broad_interests = sorted(
    broad_scores.items(),
    key=lambda x: x[1],
    reverse=True
)

print("\nBROAD INTEREST PROFILE")
print("=" * 50)

for interest, score in sorted_broad_interests:
    print(
        interest,
        "->",
        round(score, 2)
    )


# Detect main underlying interest
main_interest, main_score = sorted_broad_interests[0]

print("\nMAIN UNDERLYING INTEREST")
print("=" * 50)
print("Interest:", main_interest)
print("Score:", round(main_score, 2))


# AI-powered recommendation matching

print("\nAI RECOMMENDATION MATCHING")
print("=" * 50)

interest_embedding = model.encode(main_interest)

recommendation_scores = []

for recommendation in recommendations:

    recommendation_text = (
        recommendation["title"]
        + ". "
        + recommendation["description"]
    )

    recommendation_embedding = model.encode(
        recommendation_text
    )

    # Semantic similarity
    similarity = cos_sim(
        interest_embedding,
        recommendation_embedding
    ).item()

    # Educational value
    educational_score = recommendation["educational_value"] / 100

    # Hype penalty
    hype_penalty = recommendation["hype_score"] / 100

    # Final score
    final_score = (
        similarity * 70
        + educational_score * 25
        - hype_penalty * 25
    )

    recommendation_scores.append(
        (recommendation, similarity, final_score)
    )


# Sort recommendations
recommendation_scores.sort(
    key=lambda x: x[2],
    reverse=True
)


# Display recommendation ranking
for recommendation, similarity, score in recommendation_scores:

    print(
        recommendation["id"],
        "->",
        recommendation["title"]
    )

    print(
        "Semantic Similarity:",
        round(similarity, 4)
    )

    print(
        "Final Score:",
        round(score, 2)
    )

    print("-" * 50)


# Select best recommendation
best_recommendation, best_similarity, best_score = (
    recommendation_scores[0]
)


print("\nBEST AI RECOMMENDATION")
print("=" * 50)

print("Title:", best_recommendation["title"])
print("Category:", best_recommendation["category"])
print("Difficulty:", best_recommendation["difficulty"])
print("Semantic Similarity:", round(best_similarity, 4))
print("Final Score:", round(best_score, 2))


# Generate final hackathon output

# Select the most strongly engaged Reel
current_reel = max(
    reels,
    key=lambda reel: (
        reel["watch_percentage"],
        reel["liked"],
        reel["saved"]
    )
)

# Find the strongest evidence Reels
evidence_reels = sorted(
    reels,
    key=lambda reel: (
        reel["watch_percentage"],
        reel["liked"],
        reel["saved"]
    ),
    reverse=True
)

# Take the top 3 strongest Reels
top_evidence = evidence_reels[:3]

print("\nEVIDENCE REELS")
print("=" * 50)

for reel in top_evidence:
    print(reel["id"], "->", reel["title"])


# Calculate confidence
if best_score >= 55:
    confidence = "High"
elif best_score >= 40:
    confidence = "Medium"
else:
    confidence = "Low"


print("\n")
print("FINAL HACKATHON OUTPUT")
print("=" * 60)

print("\nCURRENT REEL:")
print(current_reel["title"])

print("\nINTEREST DETECTED:")
print(main_interest)

# Dynamic WHY section
print("\nWHY:")

print("The student strongly engaged with:")

for reel in top_evidence:
    print(
        "-",
        reel["title"],
        f"({reel['watch_percentage']}% watched)"
    )

print(
    "\nThese signals collectively indicate an underlying "
    "interest in",
    main_interest + "."
)

print("\nRECOMMENDED TECH REEL:")
print(best_recommendation["title"])

print("\nCATEGORY:")
print(best_recommendation["category"])

print("\nWHY THIS RECOMMENDATION:")
print(
    "The recommendation is semantically related to the student's "
    "underlying software engineering interest and has strong educational "
    "value while avoiding high-hype content."
)

print("\nDIFFICULTY:")
print(best_recommendation["difficulty"])

print("\nCONFIDENCE:")
print(confidence)