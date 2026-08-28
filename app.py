import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Page Configuration
st.set_page_config(
    page_title="Project Topic Recommender",
    page_icon="🎓",
    layout="wide"
)

# 2. Load and Prepare Dataset
@st.cache_data
def load_data():
    df = pd.read_csv("project_topics.csv")
    # Combine relevant text fields into a single string for TF-IDF feature extraction
    df["combined_features"] = (
        df["title"] + " " +
        df["field_category"] + " " +
        df["required_skills"] + " " +
        df["description"]
    )
    return df

df = load_data()

# 3. Application Header
st.title("🎓 Undergraduate Project Topic Recommendation System")
st.markdown(
    "Enter your technical skills and select your preferred fields to discover "
    "the best-suited capstone project topics."
)
st.divider()

# 4. Sidebar Student Inputs
st.sidebar.header("🎯 Student Profile")

all_fields = sorted(list(df["field_category"].unique()))
all_skills = sorted(list(set(" ".join(df["required_skills"]).split())))

selected_fields = st.sidebar.multiselect(
    "Select Preferred Fields:", 
    options=all_fields
)

selected_skills = st.sidebar.multiselect(
    "Select Known Skills:", 
    options=all_skills
)

additional_text = st.sidebar.text_input(
    "Additional Interests (optional):", 
    placeholder="e.g. security, cloud"
)

num_recommendations = st.sidebar.slider(
    "Number of recommendations:", 
    min_value=1, 
    max_value=5, 
    value=3
)

# 5. Recommendation Engine (TF-IDF + Cosine Similarity)
def get_recommendations(user_profile, df, top_n=3):
    vectorizer = TfidfVectorizer(stop_words="english")
    
    # Transform topic feature text into numerical vectors
    tfidf_matrix = vectorizer.fit_transform(df["combined_features"])
    
    # Transform user input profile into vector space
    user_vector = vectorizer.transform([user_profile])
    
    # Calculate Cosine Similarity between user profile and all topics
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()
    
    # Attach scores to dataframe and return top N matches
    df_copy = df.copy()
    df_copy["match_score"] = (similarity_scores * 100).round(2)
    return df_copy.sort_values(by="match_score", ascending=False).head(top_n)

# 6. Main Display Logic
if st.sidebar.button("🚀 Find Recommendations", type="primary"):
    user_profile = f"{' '.join(selected_fields)} {' '.join(selected_skills)} {additional_text}".strip()
    
    if not user_profile:
        st.warning("Please select at least one field or skill to receive recommendations.")
    else:
        results = get_recommendations(user_profile, df, top_n=num_recommendations)
        st.subheader("💡 Recommended Topics For You")
        
        for idx, row in results.iterrows():
            with st.expander(f"📌 **{row['title']}** — Match Score: `{row['match_score']}%`", expanded=True):
                col1, col2 = st.columns([1, 3])
                with col1:
                    st.write(f"**Field:** {row['field_category']}")
                    st.write(f"**Difficulty:** `{row['difficulty']}`")
                with col2:
                    st.write(f"**Description:** {row['description']}")
                    st.write(f"**Required Skills:** `{row['required_skills']}`")
else:
    st.info("👈 Use the sidebar to set your profile preferences, then click **Find Recommendations**.")