import streamlit as st
from chatbot_backend_tool import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid
import PyPDF2
from io import BytesIO
import pdfplumber
from PIL import Image
import pytesseract
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import sqlite3
import hashlib
from datetime import datetime

# =========================== Config ===========================
DB_PATH = "rag_store.db"  # SQLite file on disk

# =========================== Utilities ===========================
def generate_thread_id():
    return uuid.uuid4()

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []

def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    # Check if messages key exists in state values, return empty list if not
    return state.values.get("messages", [])

def extract_text_from_pdf_fast(file_bytes: bytes) -> str:
    text_parts = []
    try:
        reader = PyPDF2.PdfReader(BytesIO(file_bytes))
        for p in reader.pages:
            try:
                text = p.extract_text() or ""
                text_parts.append(text)
            except Exception:
                text_parts.append("")
    except Exception:
        return ""
    return "\n".join(text_parts).strip()

def extract_text_from_pdf_ocr(file_bytes: bytes, dpi=200) -> str:
    pages_text = []
    try:
        with pdfplumber.open(BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                try:
                    text = page.extract_text()
                except Exception:
                    text = None
                if text and text.strip():
                    pages_text.append(text)
                    continue
                try:
                    page_image = page.to_image(resolution=dpi).original
                    if isinstance(page_image, Image.Image):
                        ocr_text = pytesseract.image_to_string(page_image)
                        pages_text.append(ocr_text)
                    else:
                        pil_img = Image.fromarray(np.array(page_image))
                        pages_text.append(pytesseract.image_to_string(pil_img))
                except Exception:
                    pages_text.append("")
    except Exception as e:
        return f"[ERROR OCR-ing pdf: {e}]"
    return "\n".join(pages_text).strip()

def ensure_text_for_pdf(file_bytes: bytes, use_ocr_if_needed: bool = False):
    text = extract_text_from_pdf_fast(file_bytes)
    used_ocr = False
    if (not text or len(text) < 50) and use_ocr_if_needed:
        text = extract_text_from_pdf_ocr(file_bytes)
        used_ocr = True
    return text, used_ocr

# ---------------- Embeddings / Vector Store helpers ----------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_MODEL = SentenceTransformer(EMBED_MODEL_NAME)

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200):
    if not text:
        return []
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end]
        chunks.append(chunk.strip())
        if end == text_len:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def create_faiss_index_from_embeddings(embeddings: np.ndarray):
    if embeddings.size == 0:
        dim = EMBED_MODEL.get_sentence_embedding_dimension()
        index = faiss.IndexFlatL2(dim)
        return index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype("float32"))
    return index

def create_faiss_index_for_chunks(chunks, model=EMBED_MODEL):
    if not chunks:
        dim = model.get_sentence_embedding_dimension()
        index = faiss.IndexFlatL2(dim)
        return index, np.zeros((0, dim), dtype='float32')
    embeddings = model.encode(chunks, show_progress_bar=False, convert_to_numpy=True).astype('float32')
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, embeddings

def similarity_search_with_scores(index, model, chunks, query, top_k=4):
    if index is None or (index.ntotal == 0):
        return []
    q_emb = model.encode([query], convert_to_numpy=True).astype('float32')
    k = min(top_k, max(1, index.ntotal))
    D, I = index.search(q_emb, k=k)
    indices = I[0].tolist()
    distances = D[0].tolist()
    results = []
    for idx, dist in zip(indices, distances):
        if idx < 0 or idx >= len(chunks):
            continue
        results.append((chunks[idx], float(dist)))
    return results

# =========================== SQLite helpers ===========================
def get_conn():
    return sqlite3.connect(DB_PATH)

def init_db():
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY,
                filename TEXT,
                file_hash TEXT UNIQUE,
                text TEXT,
                ocr_used INTEGER,
                embed_model TEXT,
                chunk_size INTEGER,
                chunk_overlap INTEGER,
                dim INTEGER,
                created_at TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                file_id INTEGER,
                chunk_index INTEGER,
                content TEXT,
                FOREIGN KEY(file_id) REFERENCES files(id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                file_id INTEGER,
                chunk_index INTEGER,
                vector BLOB,
                PRIMARY KEY(file_id, chunk_index),
                FOREIGN KEY(file_id) REFERENCES files(id)
            )
        """)
        conn.commit()

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def load_from_db(file_hash: str, embed_model: str, chunk_size: int, chunk_overlap: int):
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT id, filename, text, ocr_used, dim
            FROM files
            WHERE file_hash=? AND embed_model=? AND chunk_size=? AND chunk_overlap=?
        """, (file_hash, embed_model, chunk_size, chunk_overlap))
        row = cur.fetchone()
        if not row:
            return None
        file_id, filename, text, ocr_used, dim = row
        cur.execute("SELECT chunk_index, content FROM chunks WHERE file_id=? ORDER BY chunk_index ASC", (file_id,))
        chunk_rows = cur.fetchall()
        chunks = []
        for idx, content in chunk_rows:
            chunks.append(content)
        cur.execute("SELECT chunk_index, vector FROM embeddings WHERE file_id=? ORDER BY chunk_index ASC", (file_id,))
        emb_rows = cur.fetchall()
        if emb_rows:
            vectors = []
            for idx, blob in emb_rows:
                vec = np.frombuffer(blob, dtype=np.float32)
                vectors.append(vec)
            if vectors:
                embeddings = np.vstack([v.reshape(1, -1) for v in vectors]).astype("float32")
            else:
                embeddings = np.zeros((0, dim or EMBED_MODEL.get_sentence_embedding_dimension()), dtype="float32")
        else:
            embeddings = np.zeros((0, dim or EMBED_MODEL.get_sentence_embedding_dimension()), dtype="float32")

        return {
            "file_id": file_id,
            "filename": filename,
            "text": text or "",
            "ocr_used": bool(ocr_used),
            "chunks": chunks,
            "embeddings": embeddings,
            "dim": int(dim) if dim else EMBED_MODEL.get_sentence_embedding_dimension(),
        }

def save_to_db(file_bytes: bytes, filename: str, text: str, ocr_used: bool,
               chunks: list, embeddings: np.ndarray,
               embed_model: str, chunk_size: int, chunk_overlap: int):
    file_hash = sha256_bytes(file_bytes)
    dim = embeddings.shape[1] if embeddings.size else EMBED_MODEL.get_sentence_embedding_dimension()
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT id FROM files WHERE file_hash=? AND embed_model=? AND chunk_size=? AND chunk_overlap=?
        """, (file_hash, embed_model, chunk_size, chunk_overlap))
        row = cur.fetchone()
        if row:
            file_id = row[0]
            cur.execute("""
                UPDATE files SET filename=?, text=?, ocr_used=?, dim=?, created_at=?
                WHERE id=?
            """, (filename, text, int(ocr_used), dim, datetime.utcnow().isoformat(), file_id))
            cur.execute("DELETE FROM chunks WHERE file_id=?", (file_id,))
            cur.execute("DELETE FROM embeddings WHERE file_id=?", (file_id,))
        else:
            cur.execute("""
                INSERT INTO files (filename, file_hash, text, ocr_used, embed_model, chunk_size, chunk_overlap, dim, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (filename, file_hash, text, int(ocr_used), embed_model, chunk_size, chunk_overlap, dim, datetime.utcnow().isoformat()))
            file_id = cur.lastrowid

        for i, ch in enumerate(chunks):
            cur.execute("INSERT INTO chunks (file_id, chunk_index, content) VALUES (?, ?, ?)", (file_id, i, ch))

        if embeddings.size:
            for i in range(embeddings.shape[0]):
                blob = embeddings[i].astype(np.float32).tobytes()
                cur.execute("INSERT INTO embeddings (file_id, chunk_index, vector) VALUES (?, ?, ?)", (file_id, i, blob))

        conn.commit()
    return file_hash

def ensure_vectorstore_from_db_or_build(file_bytes: bytes, filename: str, use_ocr: bool, chunk_size: int, chunk_overlap: int):
    file_hash = sha256_bytes(file_bytes)
    rec = load_from_db(file_hash, EMBED_MODEL_NAME, chunk_size, chunk_overlap)
    if rec and rec.get("chunks"):
        index = create_faiss_index_from_embeddings(rec["embeddings"])
        return {
            "text": rec["text"],
            "ocr_used": rec["ocr_used"],
            "chunks": rec["chunks"],
            "index": index,
            "embeddings": rec["embeddings"],
            "from_db": True,
            "file_hash": file_hash,
        }

    text, ocr_used = ensure_text_for_pdf(file_bytes, use_ocr_if_needed=use_ocr)
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap) if text else []
    if chunks:
        index, embs = create_faiss_index_for_chunks(chunks, model=EMBED_MODEL)
    else:
        dim = EMBED_MODEL.get_sentence_embedding_dimension()
        index = faiss.IndexFlatL2(dim)
        embs = np.zeros((0, dim), dtype="float32")
    save_to_db(file_bytes, filename, text, ocr_used, chunks, embs, EMBED_MODEL_NAME, chunk_size, chunk_overlap)
    return {
        "text": text,
        "ocr_used": ocr_used,
        "chunks": chunks,
        "index": index,
        "embeddings": embs,
        "from_db": False,
        "file_hash": file_hash,
    }

# DB manager helpers
def list_db_files():
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT filename, file_hash, embed_model, chunk_size, chunk_overlap, dim, created_at,
                   (SELECT COUNT(*) FROM chunks WHERE chunks.file_id = files.id) as chunk_count
            FROM files
            ORDER BY created_at DESC
        """)
        rows = cur.fetchall()
        return rows  # list of tuples

def delete_db_file_by_hash(file_hash: str):
    with get_conn() as conn:
        cur = conn.cursor()
        # find file_id(s) for hash
        cur.execute("SELECT id FROM files WHERE file_hash=?", (file_hash,))
        rows = cur.fetchall()
        if not rows:
            return False
        for (file_id,) in rows:
            cur.execute("DELETE FROM embeddings WHERE file_id=?", (file_id,))
            cur.execute("DELETE FROM chunks WHERE file_id=?", (file_id,))
            cur.execute("DELETE FROM files WHERE id=?", (file_id,))
        conn.commit()
        return True

def load_db_record_into_session(file_hash: str, embed_model: str, chunk_size: int, chunk_overlap: int):
    rec = load_from_db(file_hash, embed_model, chunk_size, chunk_overlap)
    if not rec:
        return None
    filename = rec["filename"]
    # Rebuild index
    index = create_faiss_index_from_embeddings(rec["embeddings"])
    st.session_state["uploaded_files"][filename] = {
        "bytes": None,  # original bytes not stored for privacy, unless you want to store them separately
        "text": rec["text"],
        "ocr_used": rec["ocr_used"],
    }
    st.session_state["vectorstores"][filename] = {
        "index": index,
        "chunks": rec["chunks"],
        "embeddings": rec["embeddings"],
    }
    st.session_state["file_hashes"][filename] = file_hash
    # auto-select if not present
    if filename not in st.session_state["selected_files"]:
        st.session_state["selected_files"].append(filename)
    return filename

# ======================= Session Initialization ===================
init_db()

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "uploaded_files" not in st.session_state:
    st.session_state["uploaded_files"] = {}

if "selected_files" not in st.session_state:
    st.session_state["selected_files"] = []

if "vectorstores" not in st.session_state:
    st.session_state["vectorstores"] = {}

if "file_hashes" not in st.session_state:
    st.session_state["file_hashes"] = {}

if "show_uploader" not in st.session_state:
    st.session_state["show_uploader"] = False

if "chunk_size" not in st.session_state:
    st.session_state["chunk_size"] = 1000
if "chunk_overlap" not in st.session_state:
    st.session_state["chunk_overlap"] = 200
if "use_ocr_by_default" not in st.session_state:
    st.session_state["use_ocr_by_default"] = False

if "prefer_only_from_docs" not in st.session_state:
    st.session_state["prefer_only_from_docs"] = False

add_thread(st.session_state["thread_id"])

# ============================ Sidebar ============================
st.sidebar.title("MARK 50")

if st.sidebar.button("Add File"):
    st.session_state["show_uploader"] = not st.session_state["show_uploader"]

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")
for thread_id in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)
        temp_messages = []
        for msg in messages:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            temp_messages.append({"role": role, "content": msg.content})
        st.session_state["message_history"] = temp_messages

st.sidebar.markdown("---")
st.sidebar.subheader("Uploaded files")

# Show uploader when toggled
if st.session_state["show_uploader"]:
    uploaded = st.sidebar.file_uploader("Upload PDF", type=["pdf"], key="pdf_uploader")
    st.sidebar.write("⚙️ Options:")
    st.sidebar.caption("If a PDF returns little/no text from normal extraction, enable OCR.")
    use_ocr = st.sidebar.checkbox("Use OCR when needed", value=st.session_state["use_ocr_by_default"])
    st.session_state["use_ocr_by_default"] = use_ocr

    chunk_size_in = st.sidebar.number_input("Chunk size (chars)", min_value=200, max_value=5000, value=st.session_state["chunk_size"], step=100)
    chunk_overlap_in = st.sidebar.number_input("Chunk overlap (chars)", min_value=0, max_value=1000, value=st.session_state["chunk_overlap"], step=50)
    st.session_state["chunk_size"] = int(chunk_size_in)
    st.session_state["chunk_overlap"] = int(chunk_overlap_in)

    if uploaded is not None:
        file_bytes = uploaded.read()
        filename = uploaded.name

        vs_info = ensure_vectorstore_from_db_or_build(
            file_bytes=file_bytes,
            filename=filename,
            use_ocr=use_ocr,
            chunk_size=st.session_state["chunk_size"],
            chunk_overlap=st.session_state["chunk_overlap"],
        )

        st.session_state["uploaded_files"][filename] = {
            "bytes": file_bytes,
            "text": vs_info["text"],
            "ocr_used": vs_info["ocr_used"],
        }
        st.session_state["vectorstores"][filename] = {
            "index": vs_info["index"],
            "chunks": vs_info["chunks"],
            "embeddings": vs_info["embeddings"],
        }
        st.session_state["file_hashes"][filename] = vs_info["file_hash"]

        if vs_info["from_db"]:
            st.sidebar.success(f"Loaded from DB cache: {filename} — {len(vs_info['chunks'])} chunks.")
        else:
            st.sidebar.success(f"Uploaded & indexed: {filename} — {len(vs_info['chunks'])} chunks. (Saved to DB)")

        if filename not in st.session_state["selected_files"]:
            st.session_state["selected_files"].append(filename)

# List uploaded files and allow multiple selection
if st.session_state["uploaded_files"]:
    filenames = list(st.session_state["uploaded_files"].keys())
    sel_list = st.sidebar.multiselect(
        "Select file(s) to use for context (choose none for no context)",
        options=filenames,
        default=st.session_state["selected_files"] if st.session_state["selected_files"] else []
    )
    st.session_state["selected_files"] = sel_list

    if sel_list:
        st.sidebar.markdown("**Selected file previews:**")
        for sel in sel_list:
            meta = st.session_state["uploaded_files"].get(sel, {})
            preview = (meta.get("text") or "")[:800]
            st.sidebar.markdown(f"**{sel}** — OCR used: **{meta.get('ocr_used', False)}")
            vs = st.session_state["vectorstores"].get(sel)
            if vs:
                st.sidebar.markdown(f"- Vector store chunks: **{len(vs['chunks'])}**")
                if st.sidebar.button(f"Rebuild vector store for {sel} (current chunk settings)"):
                    text = meta.get("text", "")
                    chunks = chunk_text(text, chunk_size=st.session_state["chunk_size"], overlap=st.session_state["chunk_overlap"])
                    idx, embs = create_faiss_index_for_chunks(chunks, model=EMBED_MODEL)
                    st.session_state["vectorstores"][sel] = {"index": idx, "chunks": chunks, "embeddings": embs}
                    file_bytes = st.session_state["uploaded_files"][sel]["bytes"] or b""
                    save_to_db(file_bytes, sel, text, meta.get("ocr_used", False), chunks, embs,
                               EMBED_MODEL_NAME, st.session_state["chunk_size"], st.session_state["chunk_overlap"])
                    st.sidebar.success(f"Vector store rebuilt & saved for {sel}.")
            else:
                if st.sidebar.button(f"Build vector store for {sel}"):
                    text = meta.get("text", "")
                    chunks = chunk_text(text, chunk_size=st.session_state["chunk_size"], overlap=st.session_state["chunk_overlap"])
                    idx, embs = create_faiss_index_for_chunks(chunks, model=EMBED_MODEL)
                    st.session_state["vectorstores"][sel] = {"index": idx, "chunks": chunks, "embeddings": embs}
                    file_bytes = st.session_state["uploaded_files"][sel]["bytes"] or b""
                    save_to_db(file_bytes, sel, text, meta.get("ocr_used", False), chunks, embs,
                               EMBED_MODEL_NAME, st.session_state["chunk_size"], st.session_state["chunk_overlap"])
                    st.sidebar.success(f"Vector store created & saved for {sel}.")

# Preference checkbox: prefer only from docs
prefer_only = st.sidebar.checkbox(
    "Prefer answers only from selected files (do not hallucinate)",
    value=st.session_state["prefer_only_from_docs"]
)
st.session_state["prefer_only_from_docs"] = prefer_only

# DB Manager UI
st.sidebar.markdown("---")
st.sidebar.subheader("DB Manager")
if st.sidebar.button("Refresh DB list"):
    st.session_state["_db_list_refreshed"] = datetime.utcnow().isoformat()

db_rows = list_db_files()
if not db_rows:
    st.sidebar.markdown("_No documents stored in DB yet._")
else:
    # show a compact list with action buttons
    for i, row in enumerate(db_rows):
        filename, file_hash, embed_model, chunk_size, chunk_overlap, dim, created_at, chunk_count = row
        created_at = created_at or ""
        compact = f"**{filename}** — chunks: {chunk_count} — model: {embed_model} — chunksz: {chunk_size}/{chunk_overlap}"
        st.sidebar.markdown(compact)
        cols = st.sidebar.columns([1,1,2])
        # load button
        load_key = f"db_load_{file_hash}_{i}"
        if cols[0].button("Load", key=load_key):
            loaded_name = load_db_record_into_session(file_hash, embed_model, chunk_size, chunk_overlap)
            if loaded_name:
                st.sidebar.success(f"Loaded '{loaded_name}' into session (available in Uploaded files).")
            else:
                st.sidebar.error("Could not load record with these settings from DB. It may have different chunk/embedding settings.")
        # delete button
        del_key = f"db_del_{file_hash}_{i}"
        if cols[1].button("Delete", key=del_key):
            ok = delete_db_file_by_hash(file_hash)
            if ok:
                st.sidebar.success("Deleted DB entry.")
            else:
                st.sidebar.error("DB deletion failed (not found).")
        # show created_at
        cols[2].markdown(f"`{created_at}`")

# Clear control (keeps DB file)
if st.sidebar.button("Clear uploaded files (session only)"):
    st.session_state["uploaded_files"] = {}
    st.session_state["selected_files"] = []
    st.session_state["vectorstores"] = {}
    st.session_state["file_hashes"] = {}
    st.sidebar.info("Uploaded files and vectorstores cleared (DB not deleted).")

st.sidebar.markdown("---")
st.sidebar.markdown("RAG behavior: if vectorstores exist for selected files, the app will run a semantic search and include only the top-matching chunks as context to the LLM. Selecting none means no document context will be provided to the LLM.")

# ============================ Main UI ============================
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

        # Build messages to send to chatbot.stream
    messages_to_send = []
    selected_files = st.session_state.get("selected_files", [])

    # Collect candidate hits from all files, then keep only top N overall
    all_candidate_hits = []  # list of dicts: {"file": fname, "snippet": snippet, "dist": dist}
    per_file_full_included = set()  # track files where we had to include full text (no vectorstore/hits)

    if selected_files:
        for fname in selected_files:
            if fname not in st.session_state["uploaded_files"]:
                continue
            vs = st.session_state["vectorstores"].get(fname)
            if vs and vs.get("index") and vs["index"].ntotal > 0:
                # fetch up to 4 candidates per file to ensure good coverage, we'll trim globally later
                candidate_hits = similarity_search_with_scores(vs["index"], EMBED_MODEL, vs["chunks"], user_input, top_k=4)
                for snippet, dist in candidate_hits:
                    all_candidate_hits.append({"file": fname, "snippet": snippet, "dist": dist})
            else:
                # mark that for this file we may need to include full text fallback
                per_file_full_included.add(fname)

        # sort all candidates by distance ascending and take top 3 overall
        TOP_N = 3
        all_candidate_hits_sorted = sorted(all_candidate_hits, key=lambda h: h["dist"])
        top_hits_overall = all_candidate_hits_sorted[:TOP_N]

        # Group top hits by file to build per-file context messages
        grouped_by_file = {}
        for h in top_hits_overall:
            grouped_by_file.setdefault(h["file"], []).append((h["snippet"], h["dist"]))

        # Add RAG passages (grouped) into messages_to_send, with prefer_only behavior respected
        retrieval_metadata = []  # for UI display: list of {"file": fname, "hits": [(snippet, dist), ...], "full_included": bool}
        for fname, hits in grouped_by_file.items():
            retrieved_context = "\n\n---\n\n".join([s for s, _ in hits])
            if st.session_state.get("prefer_only_from_docs"):
                doc_header = (
                    f"[DOCUMENT (RAG) : {fname}]\n"
                    "Answer ONLY using the passages below from the document. "
                    "If the passages don't contain the answer, reply: 'I don't know based on the selected documents.'\n\n"
                )
            else:
                doc_header = (
                    f"[DOCUMENT (RAG) : {fname}]\n"
                    "Use the passages below from the document to answer the user's question. "
                    "Prefer answers grounded in these passages; if the passages don't contain the answer, you may use general knowledge.\n\n"
                )
            messages_to_send.append(HumanMessage(content=doc_header + retrieved_context))
            retrieval_metadata.append({"file": fname, "hits": hits, "full_included": False})

        # For any selected file that had no vectorstore/hits, optionally include full text as fallback
        # but only if no top-hits were selected from that file (so we don't exceed total context intent)
        for fname in selected_files:
            if fname in grouped_by_file:
                continue  # already covered by top hits
            if fname in per_file_full_included:
                full_text = st.session_state["uploaded_files"][fname].get("text", "")
                if full_text:
                    if st.session_state.get("prefer_only_from_docs"):
                        doc_header = (
                            f"[DOCUMENT (FULL) : {fname}]\n"
                            "Answer ONLY using the content below from the document. "
                            "If the content doesn't contain the answer, reply: 'I don't know based on the selected documents.'\n\n"
                        )
                    else:
                        doc_header = f"[DOCUMENT (FULL) : {fname}]\nUse the following content from the document to answer the user's question.\n\n"
                    messages_to_send.append(HumanMessage(content=doc_header + full_text))
                    retrieval_metadata.append({"file": fname, "hits": [], "full_included": True})
    else:
        retrieval_metadata = []

    # finally add the user question
    messages_to_send.append(HumanMessage(content=user_input))

    # ---------------- Assistant streaming and then display retrieval metadata ----------------
    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": messages_to_send},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )

    # ------------------ Show retrieval metadata (top 3 overall) ------------------
    if selected_files:
        st.markdown("**Top 3 retrieved passages across selected files (lower distance = better):**")
        if not any((rm.get("hits") for rm in retrieval_metadata)):
            st.markdown("_No high-quality passages found from vectorstores. Some files may have been included in full._")
        for meta in retrieval_metadata:
            fname = meta["file"]
            hits = meta["hits"] or []
            if meta.get("full_included"):
                st.markdown(f"- **{fname}** — (full document included as fallback)")
                continue
            if not hits:
                continue
            st.markdown(f"- **{fname}** — showing {len(hits)} passage(s):")
            for i, (snippet, dist) in enumerate(hits, start=1):
                preview = snippet.replace("\n", " ")[:400]
                st.markdown(f"    {i}. `{dist:.4f}` — {preview}...")
    else:
        st.markdown("_No document context selected for this query._")


