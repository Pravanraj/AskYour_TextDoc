import streamlit as st
import requests

# ---------- Streamlit UI ----------
st.title("Local RAG App")
query = st.text_input("Ask a question based on the documents:")

# ---------- Call FastAPI Backend ----------
FASTAPI_URL = "http://localhost:8000/ask"  # Adjust if running FastAPI elsewhere

if query:
    with st.spinner("Thinking..."):
        try:
            response = requests.post(FASTAPI_URL, json={"question": query})
            if response.status_code == 200:
                answer = response.json()["answer"]
                st.markdown("### 📜 Answer")
                st.success(answer)
            else:
                st.error(f"Error from backend: {response.text}")
        except Exception as e:
            st.error(f"Could not connect to backend: {e}")
