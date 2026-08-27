"""
chat_manager.py
----------------
Small helper around Streamlit's session_state to store chat history.
Each message is a dict:
    {"role": "user" | "assistant", "content": str, "chart": go.Figure | None, "sources": list[str]}
"""

import streamlit as st


def init_chat_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = None
    if "data_analyzer" not in st.session_state:
        st.session_state.data_analyzer = None
    if "uploaded_file_names" not in st.session_state:
        st.session_state.uploaded_file_names = set()


def add_message(role: str, content: str, chart=None, sources=None):
    st.session_state.messages.append(
        {
            "role": role,
            "content": content,
            "chart": chart,
            "sources": sources or [],
        }
    )


def get_messages():
    return st.session_state.messages


def clear_chat():
    st.session_state.messages = []


def reset_all():
    st.session_state.messages = []
    st.session_state.rag_engine = None
    st.session_state.data_analyzer = None
    st.session_state.uploaded_file_names = set()
