import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# Load Model & Vectorizer
# ---------------------------
model = joblib.load(r"C:\Users\kotaa\Downloads\Yashwanth\email_spam_detector\spam_detector_model_1.pkl")
vectorizer = joblib.load(r"C:\Users\kotaa\Downloads\Yashwanth\email_spam_detector\tfidf_vectorizer_1.pkl")

# ---------------------------
# Streamlit App UI
# ---------------------------
st.title("📧 Email Spam Detector")
st.write("Enter your email text below to check if it's **Spam** or **Not Spam**.")

# Input text
user_input = st.text_area("Email Text", height=200)

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        # Transform input using vectorizer
        input_vector = vectorizer.transform([user_input])

        # Predict label
        prediction = model.predict(input_vector)[0]

        # Predict probabilities if available
        prob = None
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(input_vector)[0]
        else:
            # For models like LinearSVC (no predict_proba), use decision_function
            if hasattr(model, "decision_function"):
                decision_score = model.decision_function(input_vector)
                # Convert to pseudo-probabilities using sigmoid
                prob = 1 / (1 + np.exp(-decision_score))
                prob = np.append(1 - prob, prob)  # ham, spam

        # Display result
        label = "✅ Not Spam" if prediction == 0 else "🚨 Spam"
        st.subheader(f"Prediction: {label}")

        # Show probabilities
        if prob is not None:
            st.write(f"**Probability of Spam:** {prob[1]:.2f}")
            st.write(f"**Probability of Not Spam:** {prob[0]:.2f}")

            # Visualization
            fig, ax = plt.subplots()
            ax.bar(["Not Spam", "Spam"], prob, color=["green", "red"])
            ax.set_ylabel("Probability")
            ax.set_title("Prediction Probability")
            st.pyplot(fig)
