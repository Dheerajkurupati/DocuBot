import uuid
import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="DocuBot", page_icon="📄", layout="wide")
st.title("DocuBot — Ask Your PDF")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "doc_id" not in st.session_state:
    st.session_state.doc_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# --- Sidebar: upload + history ---
with st.sidebar:
    st.header("Upload a PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file and st.session_state.doc_id is None:
        with st.spinner("Processing PDF..."):
            response = requests.post(
                f"{API_URL}/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            )
        if response.status_code == 200:
            data = response.json()
            st.session_state.doc_id = data["doc_id"]
            st.success(f"Ready! {data['chunks_stored']} chunks stored.")
        else:
            st.error("Upload failed. Check the server.")

    st.divider()
    st.header("Chat History")
    if st.session_state.doc_id:
        hist = requests.get(
            f"{API_URL}/history",
            params={"session_id": st.session_state.session_id}
        )
        if hist.status_code == 200:
            items = hist.json()["history"]
            if not items:
                st.caption("No history yet.")
            for item in items:
                short_q = item["question"][:55] + "..." if len(item["question"]) > 55 else item["question"]
                with st.expander(short_q):
                    st.markdown(f"**A:** {item['answer']}")


# --- Main chat area ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if st.session_state.doc_id is None:
    st.info("Upload a PDF in the sidebar to start chatting.")
else:
    if question := st.chat_input("Ask a question about your document..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = requests.post(
                    f"{API_URL}/query",
                    json={
                        "doc_id": st.session_state.doc_id,
                        "question": question,
                        "session_id": st.session_state.session_id
                    }
                )
            if response.status_code == 200:
                data = response.json()
                answer = data["answer"]
                st.markdown(answer)

                with st.expander("Sources"):
                    for i, src in enumerate(data["sources"], 1):
                        st.markdown(f"**Chunk {i}:** {src}")

                st.session_state.messages.append({"role": "assistant", "content": answer})
            else:
                st.error("Query failed. Check the server.")
