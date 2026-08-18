# Interest hierarchy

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


def calculate_broad_interest(interest_scores):

    broad_scores = {}

    for broad_interest, related_interests in interest_hierarchy.items():

        total_score = 0

        for interest in related_interests:

            if interest in interest_scores:
                total_score += interest_scores[interest]

        # Also include the broad interest itself
        if broad_interest in interest_scores:
            total_score += interest_scores[broad_interest]

        broad_scores[broad_interest] = total_score

    return sorted(
        broad_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )