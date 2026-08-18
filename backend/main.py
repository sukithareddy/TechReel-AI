import json

print("Starting TechReel AI...")

# Load Reel data
with open("data/reels.json", "r", encoding="utf-8") as file:
    reels = json.load(file)

# Load recommendation candidates
with open("data/recommendations.json", "r", encoding="utf-8") as file:
    recommendations = json.load(file)

print("Total Reels:", len(reels))
print("Total Recommendations:", len(recommendations))
print()

# Display Reel information
for reel in reels:
    print("Reel:", reel["id"])
    print("Title:", reel["title"])
    print("Category:", reel["category"])
    print("Watch:", reel["watch_percentage"], "%")
    print("Liked:", reel["liked"])
    print("Saved:", reel["saved"])
    print("-" * 50)

# Calculate engagement scores
print("\nENGAGEMENT SCORES")
print("=" * 50)

for reel in reels:
    watch_score = reel["watch_percentage"] * 0.6
    like_score = 20 if reel["liked"] else 0
    save_score = 20 if reel["saved"] else 0

    engagement_score = watch_score + like_score + save_score

    print(reel["id"], "->", round(engagement_score, 2), "/ 100")


# Build overall interest profile
interest_scores = {}

for reel in reels:
    watch_score = reel["watch_percentage"] * 0.6
    like_score = 20 if reel["liked"] else 0
    save_score = 20 if reel["saved"] else 0

    engagement_score = watch_score + like_score + save_score

    for interest in reel["interests"]:
        if interest not in interest_scores:
            interest_scores[interest] = 0

        interest_scores[interest] += engagement_score


print("\nINTEREST PROFILE")
print("=" * 50)

sorted_interests = sorted(
    interest_scores.items(),
    key=lambda x: x[1],
    reverse=True
)

for interest, score in sorted_interests:
    print(interest, "->", round(score, 2))


# Find the student's main underlying interest
main_interest, main_score = sorted_interests[0]

print("\nMAIN INTEREST")
print("=" * 50)
print("Interest:", main_interest)
print("Score:", round(main_score, 2))


# Score recommendation candidates
print("\nRECOMMENDATION SCORES")
print("=" * 50)

recommendation_scores = []

for recommendation in recommendations:

    score = 0

    # Match with student's main interest
    if recommendation["category"] == main_interest:
        score += 50

    # Related technology categories
    related_categories = {
        "Software Engineering": [
            "DSA",
            "HLD",
            "Java",
            "Career",
            "Cloud",
            "AI",
            "Hardware"
        ]
    }

    if recommendation["category"] in related_categories.get(main_interest, []):
        score += 30

    # Reward educational content
    score += recommendation["educational_value"] * 0.2

    # Penalize hype
    score -= recommendation["hype_score"] * 0.2

    recommendation_scores.append(
        (recommendation, score)
    )


# Sort recommendations from best to worst
recommendation_scores.sort(
    key=lambda x: x[1],
    reverse=True
)

for recommendation, score in recommendation_scores:
    print(
        recommendation["id"],
        "->",
        recommendation["title"],
        "| Score:",
        round(score, 2)
    )


# Select the best recommendation
best_recommendation, best_score = recommendation_scores[0]

print("\nFINAL RECOMMENDATION")
print("=" * 50)

print("CURRENT REEL:")
print("Student's recent technology-related content")

print("\nINTEREST DETECTED:")
print(main_interest)

print("\nWHY:")
print(
    "The student shows strong engagement with programming, "
    "software engineering, coding interviews and related technology content."
)

print("\nRECOMMENDED TECH REEL:")
print(best_recommendation["title"])

print("\nCATEGORY:")
print(best_recommendation["category"])

print("\nWHY THIS RECOMMENDATION:")
print(
    "This Reel matches the student's interest in software engineering "
    "and provides useful educational value while avoiding high-hype content."
)

print("\nDIFFICULTY:")
print(best_recommendation["difficulty"])

print("\nCONFIDENCE:")
if best_score >= 45:
    print("High")
elif best_score >= 35:
    print("Medium")
else:
    print("Low")