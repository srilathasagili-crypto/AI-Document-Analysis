# 💬 AI Document Analysis Chatbot

A WhatsApp-style chat application, built with **Streamlit**, that lets you upload **PDF, DOCX, CSV, and Excel** files and ask natural-language questions about them.

- **PDF / DOCX** → answered using **RAG** (Retrieval-Augmented Generation) with **LangChain** + **ChromaDB**
- **CSV / Excel** → answered using a **Pandas** data-analysis agent
- **Charts** → generated on demand with **Plotly**
- **Chat history** → kept per browser session
- **LLM** → powered by the **OpenAI API** (configurable model names)

---

## 1. Project structure

```
document-chatbot/
├── app.py                     # Main Streamlit app (UI + routing logic)
├── src/
│   ├── config.py               # Reads API keys / settings (env or Streamlit secrets)
│   ├── document_loader.py      # Saves uploads, loads PDF/DOCX/CSV/Excel
│   ├── rag_engine.py           # LangChain + ChromaDB RAG pipeline
│   ├── data_analyzer.py        # Pandas dataframe agent for CSV/Excel Q&A
│   ├── chart_generator.py      # Plotly chart generation from a question
│   └── chat_manager.py         # Streamlit session-state chat history
├── .streamlit/
│   ├── config.toml             # Theme / server settings
│   └── secrets.toml.example    # Template for Streamlit Cloud secrets
├── data/
│   ├── uploads/                 # Uploaded files are stored here (gitignored)
│   └── chroma_db/                # Local vector DB storage (gitignored)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 2. Run it locally

**Requirements:** Python 3.10+ and an OpenAI API key.

```bash
# 1. Go into the project folder
cd document-chatbot

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env
# then open .env and paste your real OPENAI_API_KEY

# 5. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`. Upload a file from the sidebar, then start chatting.

---

## 3. How it works

1. **Upload** — PDF/DOCX files are split into chunks, embedded with OpenAI embeddings, and stored in a **ChromaDB** vector store. CSV/Excel files are loaded into a **pandas** DataFrame.
2. **Ask a question** — the sidebar "Answer using" selector controls routing (`Auto`, `Documents (RAG)`, or `Data (CSV/Excel)`). In `Auto` mode the app decides based on keywords (e.g. "average", "chart" → data; otherwise → documents).
3. **RAG answers** — a `ConversationalRetrievalChain` retrieves the most relevant chunks from ChromaDB and asks the LLM to answer using only that context, with sources shown under the reply.
4. **Data answers** — a LangChain pandas agent writes and executes pandas code against your DataFrame to compute the answer.
5. **Charts** — if your question mentions "chart", "plot", "graph", "trend", etc., a Plotly chart is generated automatically alongside the text answer.

---

## 4. Push to GitHub

```bash
cd document-chatbot
git init
git add .
git commit -m "Initial commit: AI Document Analysis Chatbot"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

Your `.env` file is excluded via `.gitignore` — your API key will **not** be pushed.

---

## 5. Deploy on Streamlit Community Cloud

1. Push the project to a GitHub repository (see above).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch `main`, and main file path `app.py`.
4. Before deploying (or after, under **Settings → Secrets**), paste in your secrets using the format in `.streamlit/secrets.toml.example`:

   ```toml
   OPENAI_API_KEY = "sk-your-real-key"
   OPENAI_CHAT_MODEL = "gpt-4o-mini"
   OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
   LLM_TEMPERATURE = "0.2"
   ```

5. Click **Deploy**. The app will build from `requirements.txt` and go live at a `*.streamlit.app` URL.

---

## 6. Notes & tips

- **Supported files:** `.pdf`, `.docx`, `.csv`, `.xlsx`, `.xls`.
- **Multiple files:** you can upload several files; RAG documents are combined into one searchable index, and each spreadsheet is kept as its own named DataFrame (the most recently uploaded one is used by default for data Q&A).
- **Resetting:** use "Clear chat" to wipe the conversation, or "Reset all" to also drop indexed documents/data.
- **Model choice:** change `OPENAI_CHAT_MODEL` / `OPENAI_EMBEDDING_MODEL` in `.env` (local) or Streamlit secrets (cloud) to use a different OpenAI model.
- **Security:** the pandas agent executes generated Python code locally to analyze your data — only upload files you trust, as is standard practice for this kind of tool.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| "No OpenAI API key found" | Make sure `.env` exists locally (copied from `.env.example`) with a real key, or that Streamlit Cloud secrets are set. |
| `ModuleNotFoundError` | Re-run `pip install -r requirements.txt` inside your activated virtual environment. |
| Upload fails on large files | Increase `maxUploadSize` in `.streamlit/config.toml`. |
| Chroma errors on redeploy | Delete the contents of `data/chroma_db/` and restart — it will rebuild automatically as you upload files. |

---

Built with Python, Streamlit, LangChain, ChromaDB, Pandas, and Plotly.
