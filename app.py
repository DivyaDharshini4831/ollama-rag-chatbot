"""
app.py
------
Flask API layer. Three endpoints:

  GET  /                      -> simple chat UI
  POST /upload                -> upload + index a document
  POST /chat                  -> ask a question (session_id keeps memory across turns)
  GET  /sessions/<id>/history -> fetch past messages for a session
"""

import os
import uuid

from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

load_dotenv()

from ingest import ingest_document
from graph import graph

app = Flask(__name__)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use pdf, docx, or txt."}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_DIR, filename)
    file.save(filepath)

    try:
        num_chunks = ingest_document(filepath)
    except Exception as e:
        return jsonify({"error": f"Failed to process document: {str(e)}"}), 500

    return jsonify({
        "message": f"Uploaded and indexed '{filename}'",
        "chunks_added": num_chunks,
    })


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    question = data.get("question")
    if not question:
        return jsonify({"error": "Missing 'question' in request body"}), 400

    # Client should reuse the same session_id across a conversation to keep
    # memory; if none is given, start a new session.
    session_id = data.get("session_id") or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}

    result = graph.invoke(
        {
            "question": question,
            "search_query": question,
            "retries": 0,
            "sufficient": False,
        },
        config=config,
    )

    sources = sorted({
        f"{d.metadata.get('source_file', '?')} (chunk {d.metadata.get('chunk_id', '?')})"
        for d in result.get("documents", [])
    })

    return jsonify({
        "session_id": session_id,
        "answer": result["current_answer"],
        "sources": sources,
    })


@app.route("/sessions/<session_id>/history", methods=["GET"])
def history(session_id):
    config = {"configurable": {"thread_id": session_id}}
    state = graph.get_state(config)

    if not state or not state.values.get("messages"):
        return jsonify({"messages": []})

    messages = [
        {"role": "user" if m.type == "human" else "assistant", "content": m.content}
        for m in state.values["messages"]
    ]
    return jsonify({"messages": messages})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
