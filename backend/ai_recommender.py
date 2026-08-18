import json
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

# Load AI embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load recommendation candidates
with open("data/recommendations.json", "r", encoding="utf-8") as file:
    recommendations = json.load(file)

# Student's detected underlying interest
main_interest = "Software Engineering"

# Convert the student's interest into an embedding
interest_embedding = model.encode(main_interest)

recommendation_scores = []

print("AI RECOMMENDATION MATCHING")
print("=" * 50)

# Compare every recommendation with the student's interest
for recommendation in recommendations:

    # Combine title and description
    recommendation_text = (
        recommendation["title"]
        + ". "
        + recommendation["description"]
    )

    # Convert recommendation meaning into embedding
    recommendation_embedding = model.encode(recommendation_text)

    # Calculate semantic similarity
    similarity = cos_sim(
        interest_embedding,
        recommendation_embedding
    ).item()

    # Reward educational content
    educational_score = recommendation["educational_value"] / 100

    # Penalize hype content
    hype_penalty = recommendation["hype_score"] / 100

    # Final recommendation score
    final_score = (
        similarity * 70
        + educational_score * 25
        - hype_penalty * 25
    )

    recommendation_scores.append(
        (recommendation, similarity, final_score)
    )

# Sort from best to worst
recommendation_scores.sort(
    key=lambda x: x[2],
    reverse=True
)

# Display results
for recommendation, similarity, score in recommendation_scores:

    print("\nID:", recommendation["id"])
    print("Title:", recommendation["title"])
    print("Category:", recommendation["category"])
    print("Semantic Similarity:", round(similarity, 4))
    print("Final Score:", round(score, 2))


# Select the best recommendation
best_recommendation, best_similarity, best_score = recommendation_scores[0]

print("\n")
print("BEST AI RECOMMENDATION")
print("=" * 50)
print("Title:", best_recommendation["title"])
print("Category:", best_recommendation["category"])
print("Difficulty:", best_recommendation["difficulty"])
print("Semantic Similarity:", round(best_similarity, 4))
print("Final Score:", round(best_score, 2))