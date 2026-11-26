
import streamlit as st
import joblib

st.set_page_config(page_title="Spam Message Detector", page_icon="📩", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("best_model.joblib")

model = load_model()

st.title("📩 Spam Message Detection System")
st.write("Enter a message below to check whether it is spam or legitimate (ham).")

message = st.text_area("Enter your message:", height=150, placeholder="Type or paste a message here...")

if st.button("Check Message"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        prediction = model.predict([message])[0]
        if prediction == "spam":
            st.error("Result: SPAM")
            st.write("This message was classified as spam by the machine-learning model.")
        else:
            st.success("Result: HAM (Legitimate)")
            st.write("This message was classified as ham by the machine-learning model.")

st.caption("This system predicts the dataset's ham/spam labels. It does not guarantee that a message is safe.")
