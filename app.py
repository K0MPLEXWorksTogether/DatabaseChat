import streamlit as st
from dotenv import load_dotenv
import os
from rag_pipeline import RAGPipeline

load_dotenv()
st.set_page_config(
    page_title="Database RAG Assistant",
    page_icon="🤖",
    layout="wide",
)

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "connected" not in st.session_state:
    st.session_state.connected = False

with st.sidebar:
    st.title("⚙️ Settings")

    connection_string = st.text_input(
        "Database Connection String",
        type="password",
        placeholder="postgresql://user:password@host:5432/database",
    )

    if not st.session_state.connected:
        if st.button("Connect", use_container_width=True):
            if not connection_string:
                st.error("Please enter a connection string.")
            else:
                try:
                    with st.spinner("Connecting to database..."):
                        pipeline = RAGPipeline(connection_string)

                        pipeline.db_context.connect()
                        pipeline._build_vector_store()

                        st.session_state.pipeline = pipeline
                        st.session_state.connected = True
                        st.session_state.messages = []

                    st.success("Connected successfully!")

                except Exception as e:
                    st.error(f"Connection failed: {e}")
    else:
        st.success("Connected")
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            if hasattr(st.session_state.pipeline, "clear_memory"):
                st.session_state.pipeline.clear_memory()
            st.rerun()

        if st.button("Disconnect", use_container_width=True):
            st.session_state.pipeline = None
            st.session_state.connected = False
            st.session_state.messages = []
            st.rerun()

st.title("🤖 Database Assistant")
st.caption("Ask questions about your database schema.")

if not st.session_state.connected:
    st.info(
        "Enter a database connection string in the sidebar and click Connect."
    )
    st.stop()

pipeline = st.session_state.pipeline

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask a question about your database...")

if prompt:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()

        try:
            with st.spinner("Thinking..."):
                response = pipeline.ask(prompt)

            placeholder.markdown(response)

        except Exception as e:
            response = f"Error: {str(e)}"
            placeholder.error(response)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
        }
    )