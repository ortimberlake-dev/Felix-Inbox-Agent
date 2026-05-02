"""
Felix Tools — Steps 2, 3 & 4
All LangChain tools Felix can call, plus plain helper functions used by the UI.

GMAIL SETUP (two steps, both required):
  1. Enable IMAP: Gmail → Settings (gear) → See all settings →
     Forwarding and POP/IMAP → Enable IMAP → Save Changes.
  2. Create an App Password:
     myaccount.google.com → Security → 2-Step Verification →
     App passwords → generate one for "Mail".
     Use the 16-character password as EMAIL_PASSWORD in your .env.

NOTE: In Gmail, folders are called "Labels". Create a label called exactly
"Inbox Agent Trigger" in Gmail settings, then move test emails into it.
"""

import imaplib
import email
import os
import re
from email.header import decode_header
from email.utils import parsedate
from datetime import datetime
import time

from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()   # no-op on Streamlit Cloud (no .env file); works fine locally


def _get_secret(key: str, default: str = "") -> str:
    """
    Read a secret from Streamlit Cloud secrets first, then fall back to an
    environment variable (set by load_dotenv() locally), then to default.

    On Streamlit Cloud there is no .env file, so os.getenv() returns nothing
    for keys that aren't in st.secrets. This wrapper tries st.secrets first so
    the app works in both environments without any code change.
    """
    try:
        import streamlit as st
        # st.secrets.get() returns None if the key is absent; fall through to env.
        value = st.secrets.get(key)
        if value:
            return value
    except Exception:
        pass   # Streamlit not available (e.g. running as a plain Python script)
    return os.getenv(key, default)


# ── CATEGORY CONFIG ───────────────────────────────────────────
# Single source of truth. Both tools and the Streamlit UI import from here.

CATEGORIES = [
    "Financial",
    "Security & Identity",
    "Career & Professional",
    "School & Academic",
    "Marketing & Promotions",
    "Tech & Subscriptions",
    "Administrative",
    "Uncategorized",
]

# Maps whatever string Felix writes → the canonical folder name on disk.
# Includes backward-compatible aliases from the Step 3 category set.
CATEGORY_MAP = {
    # Current 8-category set
    "financial":                  "Financial",
    "security & identity":        "Security & Identity",
    "security":                   "Security & Identity",
    "identity":                   "Security & Identity",
    "career & professional":      "Career & Professional",
    "career":                     "Career & Professional",
    "professional":               "Career & Professional",
    "school & academic":          "School & Academic",
    "school":                     "School & Academic",
    "academic":                   "School & Academic",
    "marketing & promotions":     "Marketing & Promotions",
    "marketing":                  "Marketing & Promotions",
    "promotions":                 "Marketing & Promotions",
    "tech & subscriptions":       "Tech & Subscriptions",
    "tech":                       "Tech & Subscriptions",
    "subscriptions":              "Tech & Subscriptions",
    "administrative":             "Administrative",
    "admin":                      "Administrative",
    "uncategorized":              "Uncategorized",
    # Backward-compat aliases from the old Step 3 category set
    "banking & security":         "Security & Identity",
    "banking & security alerts":  "Security & Identity",
    "banking":                    "Security & Identity",
}


# ── RAG VECTOR STORE ──────────────────────────────────────────
# Built once when this module is imported (i.e., at Streamlit startup).
# The FAISS index is saved to disk after the first build so that subsequent
# starts skip the embedding step entirely.

# Paths (resolved relative to this file so they work from any working directory)
_THIS_DIR      = os.path.dirname(os.path.abspath(__file__))
_RAG_PDF_PATH  = os.path.join(_THIS_DIR, "rag_files", "Felix_Category_RAG.pdf")
_FAISS_DIR     = os.path.join(_THIS_DIR, "rag_files", "felix_faiss_index")

_vector_store = None   # populated by _init_rag() below


def _init_rag():
    """
    Load or build the FAISS vector store from the RAG PDF.

    Flow:
      1. If a saved FAISS index exists in rag_files/felix_faiss_index/, load it
         (fast — no re-embedding needed).
      2. Otherwise, load the PDF → split into chunks → embed with a local
         sentence-transformer model → save the index to disk for next time.

    This function is called once at module import time. The global
    _vector_store is reused for every subsequent tool call.
    """
    global _vector_store

    # --- Lazy imports so the rest of the tools still work even if the RAG
    #     packages aren't installed yet. ---
    try:
        from langchain_community.document_loaders import PyPDFLoader
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS
    except ImportError as e:
        print(
            f"\n[Felix RAG] Import error — RAG tool will be unavailable.\n"
            f"  Missing package: {e}\n"
            f"  Run:  pip install langchain-community langchain-text-splitters "
            f"langchain-huggingface faiss-cpu sentence-transformers pypdf\n"
        )
        return

    # --- Embedding model (downloaded once, then cached by sentence-transformers) ---
    print("[Felix RAG] Loading embedding model (first run downloads ~90 MB)…")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    # --- Load from disk if index already exists ---
    if os.path.isdir(_FAISS_DIR) and os.listdir(_FAISS_DIR):
        print("[Felix RAG] Loading saved FAISS index from disk…")
        try:
            _vector_store = FAISS.load_local(
                _FAISS_DIR,
                embeddings,
                allow_dangerous_deserialization=True,   # required in langchain ≥ 0.2
            )
            print("[Felix RAG] ✓ Vector store ready (loaded from cache).")
            return
        except Exception as e:
            print(f"[Felix RAG] Cache load failed ({e}), rebuilding from PDF…")

    # --- Build from scratch ---
    if not os.path.exists(_RAG_PDF_PATH):
        print(
            f"[Felix RAG] PDF not found at '{_RAG_PDF_PATH}'. "
            "RAG tool will be unavailable."
        )
        return

    print("[Felix RAG] Building vector store from Felix_Category_RAG.pdf…")
    try:
        loader = PyPDFLoader(_RAG_PDF_PATH)
        pages  = loader.load()

        # Each category section is roughly one page (~800 words).
        # chunk_size=1000 / overlap=150 keeps most of a section in one chunk
        # while ensuring edge-case text that spans a page break isn't lost.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
        )
        chunks = splitter.split_documents(pages)
        print(f"[Felix RAG] Created {len(chunks)} chunks from {len(pages)} pages.")

        _vector_store = FAISS.from_documents(chunks, embeddings)

        # Persist to disk so future starts skip the embedding step
        os.makedirs(_FAISS_DIR, exist_ok=True)
        _vector_store.save_local(_FAISS_DIR)
        print(f"[Felix RAG] ✓ Vector store built and saved to '{_FAISS_DIR}'.")

    except Exception as e:
        print(f"[Felix RAG] Failed to build vector store: {e}")


# Build the vector store at import time (once per process)
_init_rag()


# ── PRIVATE HELPERS ───────────────────────────────────────────

def _decode_header_value(raw_value: str) -> str:
    """Decode an encoded email header (UTF-8, base64, quoted-printable, etc.)."""
    if raw_value is None:
        return ""
    parts = decode_header(raw_value)
    decoded_parts = []
    for part, charset in parts:
        if isinstance(part, bytes):
            decoded_parts.append(part.decode(charset or "utf-8", errors="replace"))
        else:
            decoded_parts.append(part)
    return " ".join(decoded_parts)


def _get_plain_text_body(msg) -> str:
    """Walk MIME parts and return the first plain-text body, or a fallback notice."""
    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            disposition  = str(part.get("Content-Disposition", ""))
            if content_type == "text/plain" and "attachment" not in disposition:
                charset = part.get_content_charset() or "utf-8"
                return part.get_payload(decode=True).decode(charset, errors="replace")
    else:
        if msg.get_content_type() == "text/plain":
            charset = msg.get_content_charset() or "utf-8"
            return msg.get_payload(decode=True).decode(charset, errors="replace")
    return "[No plain-text body — email may be HTML only]"


def _sanitize_filename(name: str) -> str:
    """Strip characters that are illegal in Windows filenames."""
    return re.sub(r'[<>:"/\\|?*\n\r\t]', "-", name).strip()


def _resolve_archive_root() -> str:
    """
    Return the archive root path.
    - Locally: reads ARCHIVE_PATH from .env (your OneDrive folder).
    - Streamlit Cloud: ARCHIVE_PATH won't exist, so files are written to
      ./Felix_Archive inside the app's working directory. They persist only
      for the current session (ephemeral filesystem), but saves still work
      for demo purposes.
    """
    path = _get_secret("ARCHIVE_PATH", "./Felix_Archive")
    # If the configured path doesn't exist and can't be created (e.g. OneDrive
    # path on a cloud server), fall back to a local relative folder gracefully.
    if not os.path.exists(path):
        try:
            os.makedirs(path, exist_ok=True)
        except OSError:
            path = "./Felix_Archive"
    return path


# ── PUBLIC UI HELPERS (not LangChain tools) ───────────────────

def scan_archive_counts() -> dict[str, int]:
    """
    Scan the archive folder and return {category: .MSG file count}.
    Called directly by app.py for the sidebar — NOT a LangChain tool.
    """
    root   = _resolve_archive_root()
    counts = {}
    for folder in CATEGORIES:
        path = os.path.join(root, folder)
        if os.path.exists(path):
            counts[folder] = len(
                [f for f in os.listdir(path) if f.upper().endswith(".MSG")]
            )
        else:
            counts[folder] = 0
    return counts


def generate_default_filename(sender: str, subject: str, date: str) -> str:
    """
    Generate a default YYMMDD Sender Subject.MSG filename from raw email fields.
    Called by app.py to pre-fill the filename input on each email card.
    """
    try:
        parsed   = parsedate(date)
        date_str = time.strftime("%y%m%d", parsed)
    except Exception:
        date_str = datetime.now().strftime("%y%m%d")

    sender_clean = re.match(r"^(.+?)\s*<", sender)
    sender_clean = sender_clean.group(1).strip() if sender_clean else sender.split("@")[0]
    sender_clean = _sanitize_filename(sender_clean)[:30]
    subject_clean = _sanitize_filename(subject)[:50]

    return f"{date_str} {sender_clean} {subject_clean}.MSG"


# ── TOOL 1: FETCH UNREAD EMAILS ───────────────────────────────

@tool
def fetch_unread_emails(_: str = "") -> str:
    """
    Connects to Gmail via IMAP and fetches all unread emails from the label
    called 'Inbox Agent Trigger'.

    Returns a formatted string with sender, subject, date, and plain-text body
    for each unread email. Returns a descriptive message if the folder is empty,
    login fails, or a connection error occurs.

    Call this tool whenever the user asks Felix to check, fetch, or process
    their inbox.
    """
    email_address = _get_secret("EMAIL_ADDRESS")
    email_password = _get_secret("EMAIL_PASSWORD")
    imap_server   = _get_secret("IMAP_SERVER", "imap.gmail.com")

    if not email_address or not email_password:
        return (
            "Error: EMAIL_ADDRESS or EMAIL_PASSWORD is missing from your .env file."
        )

    try:
        mail = imaplib.IMAP4_SSL(imap_server, port=993)
    except Exception as e:
        return f"Error connecting to IMAP server '{imap_server}': {e}"

    try:
        mail.login(email_address, email_password)
    except imaplib.IMAP4.error as e:
        return (
            f"Login failed: {e}\n\n"
            "Troubleshooting:\n"
            "  • Enable IMAP in Gmail settings.\n"
            "  • Use an App Password, not your regular Gmail password.\n"
            "    Generate one at: myaccount.google.com → Security → App passwords."
        )

    target_folder = "Inbox Agent Trigger"
    status, _ = mail.select(f'"{target_folder}"')
    if status != "OK":
        mail.logout()
        return (
            f"Could not open folder '{target_folder}'. "
            "Make sure a Gmail label with that exact name exists."
        )

    status, message_ids = mail.search(None, "UNSEEN")
    if status != "OK":
        mail.logout()
        return "Error while searching for unread emails."

    id_list = message_ids[0].split()
    if not id_list:
        mail.logout()
        return f"No unread emails found in '{target_folder}'."

    results = []
    for i, msg_id in enumerate(id_list, start=1):
        # BODY.PEEK[] fetches the full raw email WITHOUT marking it as \Seen.
        # Using (RFC822) would silently mark the message as read the moment it
        # is downloaded — which is why Felix found an empty inbox on its second
        # fetch call. PEEK avoids that entirely.
        status, msg_data = mail.fetch(msg_id, "(BODY.PEEK[])")
        if status != "OK":
            results.append(f"Email {i}: Could not fetch (skipped).")
            continue

        raw_email = msg_data[0][1]
        msg       = email.message_from_bytes(raw_email)

        sender    = _decode_header_value(msg.get("From",    "Unknown Sender"))
        subject   = _decode_header_value(msg.get("Subject", "(No Subject)"))
        date_sent = msg.get("Date", "Unknown Date")
        body      = _get_plain_text_body(msg)

        results.append(
            f"--- Email {i} of {len(id_list)} ---\n"
            f"From:    {sender}\n"
            f"Subject: {subject}\n"
            f"Date:    {date_sent}\n"
            f"Body:\n{body.strip()}\n"
        )

    mail.logout()
    print("Felix is using the fetch_unread_emails tool")
    return "\n".join(results)


# ── TOOL 2: SAVE EMAIL TO FILE ────────────────────────────────

@tool
def save_email_to_file(
    category: str,
    filename: str,
    sender: str,
    subject: str,
    date: str,
    body: str,
) -> str:
    """
    Saves a single email as a plain-text .MSG file in the correct category
    subfolder of the Felix Archive.

    The archive root is set by ARCHIVE_PATH in .env (defaults to ./Felix_Archive).
    Subfolders are created automatically if they don't exist.
    Filename collisions are resolved by appending _2, _3, etc.

    Args:
        category: One of — Financial | Security & Identity | Career & Professional |
                  School & Academic | Marketing & Promotions | Tech & Subscriptions |
                  Administrative | Uncategorized
        filename: Standardized filename, e.g. '260403 Google Security New Device.MSG'
        sender:   Full From field
        subject:  Email subject line
        date:     Raw Date header from the email
        body:     Plain-text body of the email

    Call this tool after categorizing an email and receiving user approval.
    """
    archive_root = _resolve_archive_root()
    folder_name  = CATEGORY_MAP.get(category.lower().strip(), "Uncategorized")
    folder_path  = os.path.join(archive_root, folder_name)

    try:
        os.makedirs(folder_path, exist_ok=True)
    except Exception as e:
        return f"Error creating archive folder '{folder_path}': {e}"

    safe_filename = _sanitize_filename(filename)
    if not safe_filename.upper().endswith(".MSG"):
        safe_filename += ".MSG"

    file_path = os.path.join(folder_path, safe_filename)
    base, ext = os.path.splitext(safe_filename)
    counter   = 2
    while os.path.exists(file_path):
        file_path = os.path.join(folder_path, f"{base}_{counter}{ext}")
        counter  += 1

    content = (
        f"From:      {sender}\n"
        f"Subject:   {subject}\n"
        f"Date:      {date}\n"
        f"Category:  {folder_name}\n"
        f"Archived:  {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"\n{'=' * 60}\n\n"
        f"{body}\n"
    )

    print("Felix is using the save_email_to_file tool")

    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"✓ Saved: {os.path.basename(file_path)}  →  {folder_name}/"
    except Exception as e:
        return f"Error writing file: {e}"


# ── TOOL 3: QUERY CATEGORY KNOWLEDGE ─────────────────────────

@tool
def query_category_knowledge(query: str) -> str:
    """
    Searches the Felix Email Categorization RAG document for the most relevant
    category definitions, sender signals, keyword signals, classification rules,
    and edge case guidance.

    Always call this tool before assigning a category to any email. Pass the
    email's sender name and subject line as the query so the retriever can
    surface the most relevant category definitions.

    Args:
        query: A short description of the email to classify, e.g.
               "Capital One large transaction alert" or
               "Google security alert new device signed in".

    Returns:
        Up to 3 excerpts from the knowledge document, formatted as a
        readable reference block.
    """
    if _vector_store is None:
        return (
            "RAG knowledge base is unavailable. "
            "Check that the required packages are installed and that "
            "rag_files/Felix_Category_RAG.pdf exists. "
            "Use your built-in category knowledge to proceed."
        )

    try:
        docs = _vector_store.similarity_search(query, k=3)
    except Exception as e:
        return f"Error querying knowledge base: {e}"

    if not docs:
        return "No relevant category guidance found for this query."

    # ── Terminal logging (visible in PyCharm console, not in the app) ────────
    # The entire block is assembled as a single string and flushed in one
    # print() call. This prevents interleaving when the agent calls this tool
    # multiple times in parallel — each query's output stays together.
    lines = []
    lines.append("\n" + "=" * 70)
    lines.append(f'[Felix RAG] Query: "{query}"')
    lines.append(f"[Felix RAG] {len(docs)} chunk(s) retrieved:")
    for i, doc in enumerate(docs, 1):
        page       = doc.metadata.get("page", "?")
        page_label = f"PDF p.{page + 1}" if isinstance(page, int) else f"PDF p.{page}"
        divider    = "─" * (52 - len(page_label))
        lines.append(f"\n  ── Chunk {i} ({page_label}) {divider}")
        for line in doc.page_content.strip().splitlines():
            lines.append(f"  {line}")
    lines.append("=" * 70)
    print("\n".join(lines), flush=True)
    # ─────────────────────────────────────────────────────────────────────────

    parts = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page", "?")
        parts.append(
            f"── Reference {i} (PDF page {page + 1}) ──\n"
            f"{doc.page_content.strip()}"
        )

    return "\n\n".join(parts)
