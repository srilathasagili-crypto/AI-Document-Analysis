"""
app.py
------
AI Document Analysis Chatbot
A WhatsApp-style Streamlit chat interface that lets users upload PDF,
DOCX, CSV, and Excel files, then ask natural-language questions about
them. Uses RAG (LangChain + ChromaDB) for documents and a pandas agent
for spreadsheet data, with on-demand Plotly charts.
"""

import streamlit as st

from src.config import is_configured, ALL_EXTENSIONS
from src.document_loader import classify_and_process
from src.rag_engine import RAGEngine
from src.data_analyzer import DataAnalyzer
from src.chart_generator import wants_chart, generate_chart
from src.chat_manager import (
    init_chat_state,
    add_message,
    get_messages,
    clear_chat,
    reset_all,
)

# ----------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="AI Document Analysis Chatbot",
    page_icon="💬",
    layout="wide",
)

WHATSAPP_CSS = """
<style>
.stApp { background-color: #e5ddd5; }

.chat-container {
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding: 8px 4px;
}

.bubble-row-user { display: flex; justify-content: flex-end; }
.bubble-row-assistant { display: flex; justify-content: flex-start; }

.bubble-user {
    background-color: #dcf8c6;
    color: #111;
    padding: 10px 14px;
    border-radius: 10px 10px 2px 10px;
    max-width: 70%;
    box-shadow: 0 1px 1px rgba(0,0,0,0.15);
    font-size: 0.95rem;
    white-space: pre-wrap;
    word-wrap: break-word;
}

.bubble-assistant {
    background-color: #ffffff;
    color: #111;
    padding: 10px 14px;
    border-radius: 10px 10px 10px 2px;
    max-width: 70%;
    box-shadow: 0 1px 1px rgba(0,0,0,0.15);
    font-size: 0.95rem;
    white-space: pre-wrap;
    word-wrap: break-word;
}

.bubble-sources {
    font-size: 0.75rem;
    color: #667781;
    margin-top: 6px;
}

.chat-header {
    background-color: #075e54;
    color: white;
    padding: 14px 18px;
    border-radius: 8px;
    margin-bottom: 10px;
}

.chat-header h2 { margin: 0; font-size: 1.2rem; }
.chat-header p { margin: 0; font-size: 0.8rem; opacity: 0.85; }
</style>
"""
st.markdown(WHATSAPP_CSS, unsafe_allow_html=True)

init_chat_state()

# ----------------------------------------------------------------------
# Sidebar: configuration, upload, controls
# ----------------------------------------------------------------------
with st.sidebar:
    st.title("📁 Document Chatbot")

    if not is_configured():
        st.error(
            "No Gemini API key found.\n\n"
            "Add `GEMINI_API_KEY` to your `.env` file (local) "
            "or to Streamlit secrets (cloud deployment)."
        )

    st.subheader("Upload files")
    uploaded_files = st.file_uploader(
        "PDF, DOCX, CSV, or Excel",
        type=[ext.replace(".", "") for ext in ALL_EXTENSIONS],
        accept_multiple_files=True,
    )

    if uploaded_files and is_configured():
        for uploaded_file in uploaded_files:
            if uploaded_file.name in st.session_state.uploaded_file_names:
                continue
            with st.spinner(f"Processing {uploaded_file.name}..."):
                try:
                    kind, path, payload = classify_and_process(uploaded_file)

                    if kind == "rag":
                        if st.session_state.rag_engine is None:
                            st.session_state.rag_engine = RAGEngine()
                        st.session_state.rag_engine.add_documents(payload, uploaded_file.name)

                    elif kind == "tabular":
                        if st.session_state.data_analyzer is None:
                            st.session_state.data_analyzer = DataAnalyzer()
                        st.session_state.data_analyzer.add_dataframe(uploaded_file.name, payload)

                    st.session_state.uploaded_file_names.add(uploaded_file.name)
                    st.success(f"Indexed: {uploaded_file.name}")

                except Exception as exc:
                    st.error(f"Failed to process {uploaded_file.name}: {exc}")

    if st.session_state.uploaded_file_names:
        st.subheader("Loaded files")
        for name in sorted(st.session_state.uploaded_file_names):
            st.caption(f"✅ {name}")

    has_rag = st.session_state.rag_engine is not None and st.session_state.rag_engine.has_documents()
    has_data = st.session_state.data_analyzer is not None and st.session_state.data_analyzer.has_data()

    mode_options = ["Auto"]
    if has_rag:
        mode_options.append("Documents (RAG)")
    if has_data:
        mode_options.append("Data (CSV/Excel)")

    st.subheader("Answer using")
    answer_mode = st.radio("Mode", mode_options, index=0, label_visibility="collapsed")

    if has_data:
        with st.expander("📊 Data summary"):
            st.markdown(st.session_state.data_analyzer.summary())

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🧹 Clear chat", use_container_width=True):
            clear_chat()
            st.rerun()
    with col_b:
        if st.button("♻️ Reset all", use_container_width=True):
            reset_all()
            st.rerun()

# ----------------------------------------------------------------------
# Main chat area
# ----------------------------------------------------------------------
st.markdown(
    """
    <div class="chat-header">
        <h2>💬 AI Document Analysis Chatbot</h2>
        <p>Ask questions about your uploaded PDFs, Word docs, CSVs, and spreadsheets.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="chat-container">', unsafe_allow_html=True)

for msg in get_messages():
    role_class = "bubble-row-user" if msg["role"] == "user" else "bubble-row-assistant"
    bubble_class = "bubble-user" if msg["role"] == "user" else "bubble-assistant"

    st.markdown(f'<div class="{role_class}">', unsafe_allow_html=True)
    st.markdown(f'<div class="{bubble_class}">{msg["content"]}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if msg.get("sources"):
        st.caption("📎 Sources: " + ", ".join(msg["sources"]))

    if msg.get("chart") is not None:
        st.plotly_chart(msg["chart"], use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Chat input + routing logic
# ----------------------------------------------------------------------
prompt = st.chat_input("Type a message...")

if prompt:
    if not is_configured():
        st.error("Please configure your Gemini API key before chatting.")
        st.stop()

    add_message("user", prompt)

    with st.spinner("Thinking..."):
        answer_text = ""
        sources = []
        chart = None

        chart_requested = wants_chart(prompt)

        # Decide which backend should answer this message.
        use_rag = False
        use_data = False

        if answer_mode == "Documents (RAG)":
            use_rag = True
        elif answer_mode == "Data (CSV/Excel)":
            use_data = True
        else:  # Auto mode
            if chart_requested and has_data:
                use_data = True
            elif has_data and not has_rag:
                use_data = True
            elif has_rag and not has_data:
                use_rag = True
            elif has_rag and has_data:
                # Both available: prefer data analysis if the question looks
                # numeric/tabular, otherwise fall back to document RAG.
                data_keywords = ["average", "sum", "total", "count", "how many",
                                  "maximum", "minimum", "mean", "column", "row",
                                  "chart", "graph", "plot", "trend"]
                use_data = any(k in prompt.lower() for k in data_keywords)
                use_rag = not use_data

        if chart_requested and has_data:
            df = st.session_state.data_analyzer.get_dataframe()
            chart = generate_chart(prompt, df)

        if use_data and has_data:
            answer_text = st.session_state.data_analyzer.ask(prompt)
        elif use_rag and has_rag:
            result = st.session_state.rag_engine.ask(prompt)
            answer_text = result["answer"]
            sources = result["sources"]
        elif chart is not None:
            answer_text = "Here's the chart you asked for."
        else:
            answer_text = (
                "I don't have any documents or data to answer that yet. "
                "Please upload a PDF, DOCX, CSV, or Excel file from the sidebar."
            )

    add_message("assistant", answer_text, chart=chart, sources=sources)
    st.rerun()
