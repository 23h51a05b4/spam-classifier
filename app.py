import streamlit as st
import pickle

# Load the saved vectorizer and model
with open("count_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("naive_bayes_model.pkl", "rb") as f:
    model = pickle.load(f)

# Streamlit app
st.set_page_config(page_title="Spam Classifier", page_icon="📧", layout="centered")

st.title("📧 Spam Message Classifier")
st.write("This app predicts whether a message is **Spam** or **Not Spam** using a trained Naive Bayes model.")

# Text input from user
user_input = st.text_area("Enter the message:", height=150)

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message before predicting.")
    else:
        # Transform input text using the loaded vectorizer
        transformed_text = vectorizer.transform([user_input])

        # Predict using the trained model
        prediction = model.predict(transformed_text)[0]
        prediction_proba = model.predict_proba(transformed_text)[0]

        # Display result
        if prediction == 1:  # Assuming 1 = Spam
            st.error(f"🚨 **Spam Detected!** (Confidence: {prediction_proba[1]*100:.2f}%)")
        else:
            st.success(f"✅ **Not Spam!** (Confidence: {prediction_proba[0]*100:.2f}%)")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit and Naive Bayes")