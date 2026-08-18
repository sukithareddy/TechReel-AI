import streamlit as st
import json
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="TechReel AI",
    page_icon="🤖",
    layout="wide"
)


# ==================================================
# LOAD AI MODEL
# ==================================================

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_model()


# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    with open("data/reels.json", "r", encoding="utf-8") as file:
        reels = json.load(file)

    with open("data/recommendations.json", "r", encoding="utf-8") as file:
        recommendations = json.load(file)

    return reels, recommendations


reels, recommendations = load_data()


# ==================================================
# INTEREST CONCEPTS
# ==================================================

interest_concepts = {

    "Software Engineering":
        "software development, software engineers, programming careers, building software applications",

    "Programming":
        "writing code, programming languages, coding and software development",

    "DSA":
        "data structures, algorithms, problem solving and coding interview questions",

    "Coding Interviews":
        "technical interviews, coding interviews, programming interview preparation",

    "AI":
        "artificial intelligence, machine learning, generative AI and AI applications",

    "Cloud":
        "cloud computing, AWS, Azure, Google Cloud and cloud infrastructure",

    "Cybersecurity":
        "cybersecurity, ethical hacking, network security and protecting computer systems",

    "Hardware":
        "computers, laptops, processors, GPUs and technology hardware",

    "Career":
        "technology careers, software engineering jobs, professional growth and career development"
}


# ==================================================
# CREATE INTEREST EMBEDDINGS
# ==================================================

interest_embeddings = {}

for interest, description in interest_concepts.items():

    interest_embeddings[interest] = model.encode(
        description
    )


# ==================================================
# PAGE HEADER
# ==================================================

st.title("🤖 TechReel AI")

st.subheader(
    "Make your scrolling more useful"
)

st.write(
    "AI-powered technology recommendations based on "
    "what you watch, like and save."
)

st.divider()


# ==================================================
# NEW REEL INPUT
# ==================================================

st.header("🎬 Analyze a New Tech Reel")

st.write(
    "Enter a Reel below and let AI understand "
    "what technology interest it represents."
)


title = st.text_input(
    "Reel Title",
    placeholder="Example: How to crack Python coding interviews"
)


description = st.text_area(
    "Reel Description",
    placeholder="Example: DSA patterns and Python interview questions for software engineering jobs"
)


col1, col2, col3 = st.columns(3)


with col1:

    watch_percentage = st.slider(
        "Watch Percentage",
        min_value=0,
        max_value=100,
        value=90
    )


with col2:

    liked = st.checkbox(
        "Liked 👍"
    )


with col3:

    saved = st.checkbox(
        "Saved 🔖"
    )


analyze_button = st.button(
    "🔍 Analyze Reel",
    type="primary"
)


# ==================================================
# ANALYZE NEW REEL
# ==================================================

if analyze_button:

    if not title or not description:

        st.warning(
            "Please enter both the Reel title and description."
        )

    else:

        # --------------------------------------------------
        # Create Reel embedding
        # --------------------------------------------------

        new_reel_text = (
            title
            + ". "
            + description
        )

        new_reel_embedding = model.encode(
            new_reel_text
        )


        # --------------------------------------------------
        # Calculate engagement
        # --------------------------------------------------

        watch_score = (
            watch_percentage * 0.6
        )

        like_score = (
            20 if liked else 0
        )

        save_score = (
            20 if saved else 0
        )

        engagement_score = (
            watch_score
            + like_score
            + save_score
        )


        # --------------------------------------------------
        # Find semantic interests
        # --------------------------------------------------

        new_interest_scores = []

        for interest, interest_embedding in interest_embeddings.items():

            similarity = cos_sim(
                new_reel_embedding,
                interest_embedding
            ).item()

            score = (
                similarity
                * engagement_score
            )

            new_interest_scores.append(
                (
                    interest,
                    similarity,
                    score
                )
            )


        new_interest_scores.sort(
            key=lambda x: x[2],
            reverse=True
        )


        # Top interest
        detected_interest = new_interest_scores[0][0]
        detected_similarity = new_interest_scores[0][1]


        # --------------------------------------------------
        # Display AI result
        # --------------------------------------------------

        st.divider()

        st.header("🧠 AI Analysis Result")


        result_col1, result_col2, result_col3 = st.columns(3)


        with result_col1:

            st.metric(
                "Detected Interest",
                detected_interest
            )


        with result_col2:

            st.metric(
                "Semantic Similarity",
                round(detected_similarity, 4)
            )


        with result_col3:

            st.metric(
                "Engagement Score",
                round(engagement_score, 2)
            )


        # --------------------------------------------------
        # Show interest ranking
        # --------------------------------------------------

        st.subheader(
            "🎯 AI Interest Matches"
        )

        for (
            interest,
            similarity,
            score
        ) in new_interest_scores[:5]:

            st.write(
                f"**{interest}** "
                f"— similarity: {similarity:.4f}"
            )


        # --------------------------------------------------
        # Find recommendation
        # --------------------------------------------------

        recommendation_scores = []

        interest_embedding = model.encode(
            detected_interest
        )


        for recommendation in recommendations:

            recommendation_text = (
                recommendation["title"]
                + ". "
                + recommendation["description"]
            )

            recommendation_embedding = model.encode(
                recommendation_text
            )

            similarity = cos_sim(
                interest_embedding,
                recommendation_embedding
            ).item()


            educational_score = (
                recommendation["educational_value"]
                / 100
            )

            hype_penalty = (
                recommendation["hype_score"]
                / 100
            )


            final_score = (
                similarity * 70
                + educational_score * 25
                - hype_penalty * 25
            )


            recommendation_scores.append(
                (
                    recommendation,
                    similarity,
                    final_score
                )
            )


        recommendation_scores.sort(
            key=lambda x: x[2],
            reverse=True
        )


        best_recommendation = (
            recommendation_scores[0][0]
        )

        best_similarity = (
            recommendation_scores[0][1]
        )

        best_score = (
            recommendation_scores[0][2]
        )


        # --------------------------------------------------
        # Confidence
        # --------------------------------------------------

        if best_score >= 55:

            confidence = "High"

        elif best_score >= 40:

            confidence = "Medium"

        else:

            confidence = "Low"


        # --------------------------------------------------
        # Recommendation UI
        # --------------------------------------------------

        st.divider()

        st.header(
            "🤖 AI Recommended Tech Reel"
        )

        st.success(
            best_recommendation["title"]
        )


        rec_col1, rec_col2, rec_col3 = st.columns(3)


        with rec_col1:

            st.write(
                "**Category:**",
                best_recommendation["category"]
            )


        with rec_col2:

            st.write(
                "**Difficulty:**",
                best_recommendation["difficulty"]
            )


        with rec_col3:

            st.write(
                "**Confidence:**",
                confidence
            )


        st.metric(
            "Recommendation Score",
            round(best_score, 2)
        )


        # --------------------------------------------------
        # Explanation
        # --------------------------------------------------

        st.subheader(
            "💡 Why this recommendation?"
        )

        st.write(
            f"The Reel is strongly related to "
            f"**{detected_interest}**. "
            f"The AI found a semantic similarity of "
            f"**{detected_similarity:.4f}** and selected "
            f"educational content while penalizing "
            f"high-hype recommendations."
        )


# ==================================================
# EXISTING USER PROFILE
# ==================================================

st.divider()

st.header(
    "📊 Existing Student Interest Profile"
)

st.write(
    "This section uses the student's existing "
    "Reel history from `reels.json`."
)


# ==================================================
# CALCULATE EXISTING INTEREST PROFILE
# ==================================================

interest_scores = {}


for reel in reels:

    reel_text = (
        reel["title"]
        + ". "
        + reel["description"]
    )

    reel_embedding = model.encode(
        reel_text
    )


    watch_score = (
        reel["watch_percentage"] * 0.6
    )

    like_score = (
        20 if reel["liked"] else 0
    )

    save_score = (
        20 if reel["saved"] else 0
    )


    engagement_score = (
        watch_score
        + like_score
        + save_score
    )


    for interest, interest_embedding in interest_embeddings.items():

        similarity = cos_sim(
            reel_embedding,
            interest_embedding
        ).item()


        combined_score = (
            similarity
            * engagement_score
        )


        if interest not in interest_scores:

            interest_scores[interest] = 0


        interest_scores[interest] += combined_score


sorted_interests = sorted(
    interest_scores.items(),
    key=lambda x: x[1],
    reverse=True
)


# ==================================================
# BROAD INTEREST PROFILE
# ==================================================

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

            total_score += (
                interest_scores[interest]
            )


    if broad_interest in interest_scores:

        total_score += (
            interest_scores[broad_interest]
        )


    broad_scores[broad_interest] = total_score


sorted_broad_interests = sorted(
    broad_scores.items(),
    key=lambda x: x[1],
    reverse=True
)


main_interest, main_score = (
    sorted_broad_interests[0]
)


# ==================================================
# DISPLAY PROFILE
# ==================================================

profile_col1, profile_col2 = st.columns(2)


with profile_col1:

    st.metric(
        "Main Interest",
        main_interest
    )


with profile_col2:

    st.metric(
        "Interest Score",
        round(main_score, 2)
    )


with st.expander(
    "📈 View complete interest profile"
):

    for interest, score in sorted_interests:

        st.write(
            f"**{interest}** → "
            f"{score:.2f}"
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "TechReel AI • Semantic AI + Behavioral Analysis + Explainable Recommendations"
)