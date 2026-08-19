# RAG Chatbot with Memory (Flask + LangChain + LangGraph)

A document Q&A chatbot that:
- Accepts PDF/DOCX/TXT uploads via a Flask API
- Chunks and embeds them with LangChain, stored in a local Chroma vector DB
- Uses LangGraph to manage multi-turn memory and to **loop back and retry
  retrieval** if the first answer wasn't good enough

---

## 1. Project structure

```
rag-chatbot/
├── app.py            # Flask API (upload, chat, history endpoints)
├── ingest.py          # Document loading, chunking, embedding
├── graph.py            # LangGraph: the agent's state machine
├── requirements.txt
├── .env.example
├── templates/
│   └── index.html      # Minimal browser UI for testing
└── uploads/             # Uploaded files land here
```

## 2. Setup

**Requirements:** Python 3.10+ and an OpenAI API key (get one at
platform.openai.com — this project uses `gpt-4o-mini` and
`text-embedding-3-small`, both inexpensive).

```bash
# 1. Unzip and enter the project
cd rag-chatbot

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env
# then open .env and paste your OPENAI_API_KEY
```

## 3. Run it

```bash
python app.py
```

Open **http://localhost:5000** in your browser. You'll see a simple UI:
1. Upload a PDF/DOCX/TXT file — it gets chunked, embedded, and stored.
2. Ask questions about it in the chat box.
3. Ask follow-up questions ("what about the second point?") — the bot
   remembers the conversation because of LangGraph's memory.

### Using the API directly (curl)

```bash
# Upload a document
curl -X POST -F "file=@yourfile.pdf" http://localhost:5000/upload

# Ask a question (save the session_id from the response to continue the conversation)
curl -X POST http://localhost:5000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?"}'

# Follow-up, reusing session_id
curl -X POST http://localhost:5000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Can you elaborate on that?", "session_id": "PASTE_SESSION_ID_HERE"}'

# View conversation history for a session
curl http://localhost:5000/sessions/PASTE_SESSION_ID_HERE/history
```

## 4. How it works (concept recap)

**Ingestion (`ingest.py`)**
`load file -> split into ~1000-char chunks (200-char overlap) -> embed each
chunk -> store in Chroma`. Overlap prevents losing context right at a chunk
boundary. Embeddings are vectors that place semantically similar text close
together, which is what makes similarity search work.

**LangGraph state machine (`graph.py`)**
This is the core learning piece. Instead of a linear chain, it's a graph
with a loop:

```
START -> retrieve -> generate -> grade
grade --(insufficient, retries left)--> rewrite_query -> retrieve  (loops back)
grade --(sufficient OR out of retries)--> finalize -> END
```

- **State** (`GraphState`) is a typed dict that flows through every node —
  it holds the question, retrieved docs, current answer, retry count, and
  the persisted chat history.
- **`messages`** uses LangGraph's `add_messages` reducer, which appends
  rather than overwrites — this is what gives you conversation history.
- **Conditional edges** (`route_after_grade`) are what make this an agent
  rather than a fixed pipeline: the graph decides at runtime whether to
  loop back for better context or finish.
- **`MemorySaver`** is a checkpointer that saves the full state per
  `thread_id`. In `app.py`, `session_id` from the client becomes the
  `thread_id`, so each browser session/user gets isolated memory.

**Flask API (`app.py`)**
Thin layer: `/upload` runs ingestion, `/chat` invokes the graph with a
`thread_id`, `/sessions/<id>/history` reads back the saved state.

## 5. Things to try next (to deepen understanding)

- **Swap Chroma for FAISS or Pinecone** — change `get_vectorstore()` in
  `ingest.py`; notice the rest of the app doesn't need to change (that's
  the point of LangChain's vector store abstraction).
- **Persist memory across restarts** — `MemorySaver` is in-process only.
  Replace it with LangGraph's `SqliteSaver` so conversations survive a
  server restart.
- **Add streaming** — use `graph.stream()` instead of `graph.invoke()` and
  send tokens to the client as they're generated.
- **Multiple documents / collections** — namespace chunks per user or per
  document set so uploads don't all mix into one shared index.
- **Better query rewriting** — right now `rewrite_query_node` does one
  simple LLM rewrite; try logging both attempts to see how it changes
  retrieval results.

## 6. Troubleshooting

- **`openai.AuthenticationError`** — check `.env` has a valid
  `OPENAI_API_KEY` and that you ran `cp .env.example .env` (not just edited
  the example file).
- **`ModuleNotFoundError`** — make sure your virtual environment is
  activated before `pip install -r requirements.txt` and before `python app.py`.
- **Chroma errors on second run** — delete the `chroma_db/` folder to reset
  the vector store if it gets into a bad state during experimentation.
