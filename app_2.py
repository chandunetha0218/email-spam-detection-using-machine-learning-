import streamlit as st
import joblib

# ----------------------------
# Load Model and Vectorizer
# ----------------------------
model = joblib.load(r"C:\Users\kotaa\Downloads\Yashwanth\email_spam_detector\spam_detector_model_2.pkl")
vectorizer = joblib.load(r"C:\Users\kotaa\Downloads\Yashwanth\email_spam_detector\tfidf_vectorizer_2.pkl")

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Email Spam Detector", layout="centered")
st.title("📧 Email Spam Detection App")

st.write("Enter any email text below and check if it's **Spam** or **Not Spam**.")

# Input email text
email_text = st.text_area("✍️ Enter Email Content:", height=150)

if st.button("🔍 Check Spam or Not"):
    if email_text.strip() == "":
        st.warning("Please enter some email content.")
    else:
        # ----------------------------
        # Preprocess and Predict
        # ----------------------------
        email_tfidf = vectorizer.transform([email_text])  # Apply same TF-IDF transformation
        prediction = model.predict(email_tfidf)[0]

        # Check if model supports predict_proba
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(email_tfidf)[0][1]
        else:
            proba = None

        # ----------------------------
        # Show Result
        # ----------------------------
        if prediction == 1:
            st.error("🚨 This email is **SPAM** ❌")
        else:
            st.success("✅ This email is **NOT SPAM**")

        if proba is not None:
            st.info(f"Spam Probability: **{proba:.2f}**")
