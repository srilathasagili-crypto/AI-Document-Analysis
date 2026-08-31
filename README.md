# 💬 AI Document Analysis Chatbot (Gemini Edition)

A WhatsApp-style chat application, built with **Streamlit**, that lets you upload **PDF, DOCX, CSV, and Excel** files and ask natural-language questions about them.

- **PDF / DOCX** → answered using **RAG** (Retrieval-Augmented Generation) with **LangChain** + **ChromaDB**
- **CSV / Excel** → answered using a **Pandas** data-analysis agent
- **Charts** → generated on demand with **Plotly**
- **Chat history** → kept per browser session
- **LLM** → powered by **Google Gemini** (via the Gemini API)
- **Embeddings** → local, free **Sentence-Transformers** model (no API key or cost — runs on-device)

---

## 1. Project structure

```
document-chatbot/
├── app.py                     # Main Streamlit app (UI + routing logic)
├── src/
│   ├── config.py               # Reads API keys / settings (env or Streamlit secrets)
│   ├── document_loader.py      # Saves uploads, loads PDF/DOCX/CSV/Excel
│   ├── rag_engine.py           # LangChain + ChromaDB RAG pipeline (Gemini + Sentence-Transformers)
│   ├── data_analyzer.py        # Pandas dataframe agent for CSV/Excel Q&A (Gemini)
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

**Requirements:** Python 3.10+ and a Google Gemini API key.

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
# then open .env and paste your real GEMINI_API_KEY

# 5. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`. Upload a file from the sidebar, then start chatting.

> **Note:** the first time you run the app, the Sentence-Transformers embedding model (`all-MiniLM-L6-v2`, ~80MB) will be downloaded automatically and cached locally. This requires an internet connection once; after that it runs fully offline for embeddings.

---

## 3. Getting a Gemini API key

1. Go to [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Sign in with a Google account and click **Create API key**.
3. Copy the key into `.env` (local) or Streamlit Cloud secrets (deployment) as `GEMINI_API_KEY`.

Gemini offers a free tier suitable for development and light use.

---

## 4. How it works

1. **Upload** — PDF/DOCX files are split into chunks, embedded locally with a **Sentence-Transformers** model, and stored in a **ChromaDB** vector store. CSV/Excel files are loaded into a **pandas** DataFrame.
2. **Ask a question** — the sidebar "Answer using" selector controls routing (`Auto`, `Documents (RAG)`, or `Data (CSV/Excel)`). In `Auto` mode the app decides based on keywords (e.g. "average", "chart" → data; otherwise → documents).
3. **RAG answers** — a `ConversationalRetrievalChain` retrieves the most relevant chunks from ChromaDB and asks **Gemini** to answer using only that context, with sources shown under the reply.
4. **Data answers** — a LangChain pandas agent (ReAct-style, compatible with Gemini) writes and executes pandas code against your DataFrame to compute the answer.
5. **Charts** — if your question mentions "chart", "plot", "graph", "trend", etc., a Plotly chart is generated automatically alongside the text answer.

---

## 5. Push to GitHub

```bash
cd document-chatbot
git init
git add .
git commit -m "Initial commit: AI Document Analysis Chatbot (Gemini edition)"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

Your `.env` file is excluded via `.gitignore` — your API key will **not** be pushed.

---

## 6. Deploy on Streamlit Community Cloud

1. Push the project to a GitHub repository (see above).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch `main`, and main file path `app.py`.
4. Before deploying (or after, under **Settings → Secrets**), paste in your secrets using the format in `.streamlit/secrets.toml.example`:

   ```toml
   GEMINI_API_KEY = "your-real-gemini-key"
   GEMINI_CHAT_MODEL = "gemini-1.5-flash"
   EMBEDDING_MODEL = "all-MiniLM-L6-v2"
   LLM_TEMPERATURE = "0.2"
   ```

5. Click **Deploy**. The app will build from `requirements.txt` and go live at a `*.streamlit.app` URL.

> **Note:** `sentence-transformers` and its model download add some extra build/startup time and memory on Streamlit Cloud's free tier compared to an API-only embedding approach — this is expected, since embeddings now run locally instead of via a paid API.

---

## 7. Notes & tips

- **Supported files:** `.pdf`, `.docx`, `.csv`, `.xlsx`, `.xls`.
- **Multiple files:** you can upload several files; RAG documents are combined into one searchable index, and each spreadsheet is kept as its own named DataFrame (the most recently uploaded one is used by default for data Q&A).
- **Resetting:** use "Clear chat" to wipe the conversation, or "Reset all" to also drop indexed documents/data.
- **Model choice:** change `GEMINI_CHAT_MODEL` in `.env` (local) or Streamlit secrets (cloud) to use a different Gemini model (e.g. `gemini-1.5-pro`). Change `EMBEDDING_MODEL` to any compatible Sentence-Transformers model name.
- **Security:** the pandas agent executes generated Python code locally to analyze your data — only upload files you trust, as is standard practice for this kind of tool.
- **No OpenAI dependency:** this project uses Google Gemini for generation and a local Sentence-Transformers model for embeddings — no OpenAI API key is required or used anywhere.

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| "No Gemini API key found" | Make sure `.env` exists locally (copied from `.env.example`) with a real key, or that Streamlit Cloud secrets are set. |
| `ModuleNotFoundError` | Re-run `pip install -r requirements.txt` inside your activated virtual environment. |
| Slow first run / model download | The embedding model downloads once on first use and is cached — subsequent runs are fast. |
| Upload fails on large files | Increase `maxUploadSize` in `.streamlit/config.toml`. |
| Chroma errors on redeploy | Delete the contents of `data/chroma_db/` and restart — it will rebuild automatically as you upload files. |

---

Built with Python, Streamlit, LangChain, Google Gemini, Sentence-Transformers, ChromaDB, Pandas, and Plotly.
