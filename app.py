import streamlit as st
import pickle
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# ----------------------------
# PAGE SETTINGS
# ----------------------------

st.set_page_config(
    page_title="Fake Job Detection",
    page_icon="🛡️",
    layout="centered"
)


# ----------------------------
# SIMPLE STYLING
# ----------------------------

st.markdown("""
<style>

.main {
    background-color: #0f172a;
}

h1 {
    text-align: center;
    color: white;
}

.stTextArea textarea {
    border-radius: 10px;
    font-size: 16px;
}

.stButton button {
    width: 100%;
    height: 50px;
    border-radius: 10px;
    font-size: 18px;
    font-weight: bold;
}

.result {
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ----------------------------
# LOAD SAVED MODEL
# ----------------------------

model = pickle.load(open("model.pkl", "rb"))

vectorizer = pickle.load(
    open("vectorizer.pkl", "rb")
)


# ----------------------------
# TEXT CLEANING
# ----------------------------

def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-zA-Z ]", "", text)

    words = text.split()

    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    return " ".join(words)


# ----------------------------
# TITLE
# ----------------------------

st.title("Fake Job Posting Detection System")

st.write(
    "Machine Learning based system "
    "for detecting fraudulent job postings."
)


# ----------------------------
# USER INPUT
# ----------------------------

job_input = st.text_area(
    "Enter Job Description",
    height=250
)


# ----------------------------
# PREDICTION
# ----------------------------

if st.button("Analyze Job Posting"):

    if job_input.strip() == "":

        st.warning("Please enter a job description.")

    else:

        cleaned_text = clean_text(job_input)

        vectorized_text = vectorizer.transform(
            [cleaned_text]
        )

        probability = model.predict_proba(
            vectorized_text
        )

        fraud_probability = probability[0][1] * 100

        if fraud_probability > 50:

            st.markdown(
                f"""
                <div class='result'
                style='background-color:#7f1d1d;color:white;'>

                ⚠️ Fraudulent Job Posting

                <br><br>

                Fraud Probability:
                {fraud_probability:.2f}%

                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                f"""
                <div class='result'
                style='background-color:#14532d;color:white;'>

                ✅ Legitimate Job Posting

                <br><br>

                Fraud Probability:
                {fraud_probability:.2f}%

                </div>
                """,
                unsafe_allow_html=True
            )

st.write("---")

st.caption(
    "Developed using Streamlit and Machine Learning"
)