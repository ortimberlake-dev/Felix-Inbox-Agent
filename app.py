import streamlit as st
from Felix_step_4 import chat, get_initial_messages
from Felix_tools import (
    fetch_unread_emails,
    save_email_to_file,
    scan_archive_counts,
    generate_default_filename,
    CATEGORIES,
)
import base64
import re
from datetime import datetime


# ── IMAGE HELPERS ─────────────────────────────────────────────

def get_image_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# ── EMAIL PARSING ─────────────────────────────────────────────

def parse_emails(raw_text: str) -> list[dict]:
    """
    Converts the structured output of fetch_unread_emails into a list of dicts
    with keys: from, subject, date, body.
    """
    emails = []
    blocks = re.split(r"---\s*Email \d+ of \d+\s*---", raw_text)
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        from_match    = re.search(r"From:\s*(.+)",     block)
        subject_match = re.search(r"Subject:\s*(.+)",  block)
        date_match    = re.search(r"Date:\s*(.+)",     block)
        body_match    = re.search(r"Body:\n([\s\S]*)", block)
        emails.append({
            "from":    from_match.group(1).strip()    if from_match    else "Unknown Sender",
            "subject": subject_match.group(1).strip() if subject_match else "(No Subject)",
            "date":    date_match.group(1).strip()    if date_match    else "Unknown Date",
            "body":    body_match.group(1).strip()    if body_match    else "",
        })
    return emails


def extract_sender_name(from_field: str) -> str:
    """Pull the display name out of 'Name <email@domain.com>'."""
    match = re.match(r"^(.+?)\s*<", from_field)
    return match.group(1).strip() if match else from_field


# ── CATEGORY ICON MAP ─────────────────────────────────────────

CATEGORY_ICONS = {
    "Financial":             "💰",
    "Security & Identity":   "🔐",
    "Career & Professional": "💼",
    "School & Academic":     "🎓",
    "Marketing & Promotions":"📣",
    "Tech & Subscriptions":  "💻",
    "Administrative":        "📋",
    "Uncategorized":         "📂",
}

CATEGORY_BADGE_CLASS = {
    "Financial":             "badge-financial",
    "Security & Identity":   "badge-banking",
    "Career & Professional": "badge-professional",
    "School & Academic":     "badge-academic",
    "Marketing & Promotions":"badge-marketing",
    "Tech & Subscriptions":  "badge-tech",
    "Administrative":        "badge-administrative",
    "Uncategorized":         "badge-uncategorized",
}


# ── ASSET PATHS ───────────────────────────────────────────────

felix_icon          = "images/Felix_icon.png"
company_logo_simple = "images/Felix_logo_simple.png"


# ── PAGE CONFIG ───────────────────────────────────────────────

st.set_page_config(
    page_title="Felix | Inbox Assistant",
    page_icon="📧",
    layout="wide"
)

logo_b64 = get_image_base64(felix_icon)


# ── GLOBAL CSS ────────────────────────────────────────────────

st.markdown(f"""
<style>
    /* ── Background ── */
    .stApp {{
        background-color: #f7f8f5;
        background-image: radial-gradient(#c8d8c0 1px, transparent 1px);
        background-size: 24px 24px;
    }}

    /* ── Main white card ── */
    .block-container {{
        background-color: #ffffff;
        border-radius: 16px;
        padding: 2rem;
        box-shadow: 0 2px 12px rgba(100, 130, 100, 0.08);
        margin-top: 1rem;
    }}

    /* ── Top header bar ── */
    header[data-testid="stHeader"] {{
        background-color: #6b8f71;
        height: 56px;
    }}

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {{
        background-color: #f0f4ef;
        border-right: 1px solid #c8d8c0;
    }}

    /* ── Chat messages ── */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
        background-color: #eef3eb;
        border-radius: 12px;
        border-left: 3px solid #6b8f71;
        padding: 0.5rem;
    }}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {{
        background-color: #fafaf8;
        border-radius: 12px;
        border-left: 3px solid #c8d8c0;
        padding: 0.5rem;
    }}
    [data-testid="stChatInput"] {{
        border: 1.5px solid #6b8f71 !important;
        border-radius: 12px !important;
        background-color: #ffffff !important;
    }}

    /* ── Misc ── */
    hr {{ border-color: #c8d8c0; }}
    .stCaption {{ color: #6b8f71 !important; }}

    /* ── Email body preview ── */
    .email-meta {{
        color: #777;
        font-size: 0.82rem;
        margin-bottom: 0.2rem;
    }}
    .email-body-preview {{
        color: #555;
        font-size: 0.85rem;
        line-height: 1.5;
        margin-top: 0.6rem;
        padding-top: 0.6rem;
        border-top: 1px solid #eee;
        white-space: pre-wrap;
    }}

    /* ── Category badges ── */
    .badge {{
        display: inline-block;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }}
    .badge-pending        {{ background:#f0f0f0;   color:#888;    }}
    .badge-saved          {{ background:#e8f5e9;   color:#2e7d32; }}
    .badge-financial      {{ background:#e8f5e9;   color:#2e7d32; }}
    .badge-banking        {{ background:#fff3e0;   color:#e65100; }}
    .badge-professional   {{ background:#e3f2fd;   color:#1565c0; }}
    .badge-academic       {{ background:#ede7f6;   color:#4527a0; }}
    .badge-marketing      {{ background:#fff8e1;   color:#f57f17; }}
    .badge-tech           {{ background:#e0f2f1;   color:#00695c; }}
    .badge-administrative {{ background:#f3e5f5;   color:#6a1b9a; }}
    .badge-uncategorized  {{ background:#f5f5f5;   color:#757575; }}

    /* ── Sidebar folder rows ── */
    .folder-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.45rem 0.7rem;
        border-radius: 8px;
        margin-bottom: 0.25rem;
        font-size: 0.88rem;
        color: #3d5c41;
    }}
    .folder-row:hover {{ background-color: #dde8dd; }}
    .folder-count {{
        background: #c8d8c0;
        color: #3d5c41;
        border-radius: 12px;
        padding: 1px 9px;
        font-size: 0.75rem;
        font-weight: 600;
    }}
    .folder-count-active {{
        background: #6b8f71;
        color: #ffffff;
        border-radius: 12px;
        padding: 1px 9px;
        font-size: 0.75rem;
        font-weight: 600;
    }}

    /* ── Fixed logo pin in header ── */
    .felix-logo-pin {{
        position: fixed;
        top: 8px;
        left: 16px;
        z-index: 999;
    }}

    /* ── Save confirmation banner ── */
    .save-confirm {{
        background: #e8f5e9;
        border-left: 4px solid #4caf50;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-size: 0.85rem;
        color: #2e7d32;
        margin-top: 0.5rem;
    }}
</style>

<div class="felix-logo-pin">
    <img src="data:image/png;base64,{logo_b64}" height="42px">
</div>
""", unsafe_allow_html=True)


# ── SESSION STATE ─────────────────────────────────────────────

if "messages"       not in st.session_state:
    st.session_state.messages       = get_initial_messages()
if "fetched_emails" not in st.session_state:
    st.session_state.fetched_emails = []
if "fetch_status"   not in st.session_state:
    st.session_state.fetch_status   = None   # None | "success" | "empty" | "error"
if "fetch_error"    not in st.session_state:
    st.session_state.fetch_error    = ""
if "fetch_count"    not in st.session_state:
    st.session_state.fetch_count    = 0
if "fetch_time"     not in st.session_state:
    st.session_state.fetch_time     = None
if "saved_indices"  not in st.session_state:
    st.session_state.saved_indices  = set()   # indices of emails already saved
if "save_results"   not in st.session_state:
    st.session_state.save_results   = {}      # index → "✓ Saved: filename → folder/"
if "processing"     not in st.session_state:
    st.session_state.processing     = False   # True while Felix is working


# ── SIDEBAR ───────────────────────────────────────────────────

with st.sidebar:

    st.image(company_logo_simple, width=155)
    st.markdown("---")

    # ── Fetch & Process button ────────────────────────────────
    # One click does the full pipeline:
    #   1. Fetch emails for display (PEEK — does not mark as read)
    #   2. Ask Felix to fetch, categorize, save, and summarise
    #      (Felix's internal fetch also uses PEEK, so emails are still
    #       UNSEEN when Felix calls the tool — no more empty-inbox bug)
    #   3. Felix's summary appears in the Ask Felix tab automatically

    btn_label = "⏳  Processing…" if st.session_state.processing else "📥  Fetch & Process"
    btn_disabled = st.session_state.processing

    if st.button(btn_label, use_container_width=True, type="primary",
                 disabled=btn_disabled):

        st.session_state.processing = True

        # ── Step 1: fetch for the Inbox tab display ───────────
        with st.spinner("Connecting to inbox…"):
            raw = fetch_unread_emails.invoke("")

        is_error = (raw.startswith("Error")
                    or raw.startswith("Login failed")
                    or raw.startswith("Could not"))
        is_empty = raw.startswith("No unread")

        if is_error:
            st.session_state.fetch_status   = "error"
            st.session_state.fetch_error    = raw
            st.session_state.fetched_emails = []
            st.session_state.processing     = False

        elif is_empty:
            st.session_state.fetch_status   = "empty"
            st.session_state.fetched_emails = []
            st.session_state.processing     = False

        else:
            # Parse and store for the Inbox tab
            parsed = parse_emails(raw)
            n      = len(parsed)
            st.session_state.fetched_emails = parsed
            st.session_state.fetch_count    = n
            st.session_state.fetch_time     = datetime.now().strftime("%H:%M")
            st.session_state.saved_indices  = set()
            st.session_state.save_results   = {}

            # ── Step 2: hand off to Felix ─────────────────────
            # Emails are still UNSEEN (PEEK fetch above didn't mark them).
            # Felix will call fetch_unread_emails internally, which also
            # uses PEEK, so it receives the same emails without conflict.
            process_prompt = (
                f"I've loaded {n} unread email{'s' if n != 1 else ''} from my "
                f"Inbox Agent Trigger folder. Please:\n"
                f"1. Fetch them using your tool\n"
                f"2. Consult the knowledge document for each one\n"
                f"3. Save every email to the archive\n"
                f"4. Reply with a concise summary that shows:\n"
                f"   - How many emails landed in each category\n"
                f"   - One key highlight (sender + subject) per category\n"
                f"   - Flag any emails you placed in Uncategorized\n"
            )

            with st.spinner(
                f"Felix is categorizing and saving {n} "
                f"email{'s' if n != 1 else ''}… this may take a moment."
            ):
                reply, updated_msgs = chat(
                    st.session_state.messages, process_prompt
                )
                st.session_state.messages = updated_msgs

            # Mark all inbox cards as saved (Felix handled them)
            st.session_state.saved_indices  = set(range(n))
            st.session_state.fetch_status   = "processed"
            st.session_state.processing     = False

        st.rerun()

    # ── Status line ───────────────────────────────────────────
    status = st.session_state.fetch_status
    if status == "processed":
        n = st.session_state.fetch_count
        st.success(
            f"✅ {n} email{'s' if n != 1 else ''} processed · "
            f"{st.session_state.fetch_time}"
        )
        st.caption("See **Ask Felix** tab for Felix's summary →")
    elif status == "empty":
        st.info("No unread emails found in folder")
    elif status == "error":
        st.error("Connection failed — see details below")
        with st.expander("Error details"):
            st.code(st.session_state.fetch_error)
    else:
        st.caption("Press the button to fetch and process your inbox")

    st.markdown("---")

    # ── Archive folder counts (live from disk) ────────────────
    st.markdown("**📁 Archive Folders**")

    counts = scan_archive_counts()   # scans disk on every sidebar render

    for category in CATEGORIES:
        icon  = CATEGORY_ICONS[category]
        count = counts[category]
        count_class = "folder-count-active" if count > 0 else "folder-count"
        st.markdown(
            f'<div class="folder-row">'
            f'  <span>{icon}&nbsp; {category}</span>'
            f'  <span class="{count_class}">{count}</span>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")

    # Total saved
    total = sum(counts.values())
    if total > 0:
        st.caption(f"**{total}** email{'s' if total != 1 else ''} archived total")
    else:
        st.caption("Archive is empty — save emails to populate folders")


# ── MAIN AREA ─────────────────────────────────────────────────

st.title("Felix")
st.caption("Inbox Assistant — sort, categorize, and archive your emails")
st.markdown("---")

tab_inbox, tab_chat = st.tabs(["📥  Inbox", "💬  Ask Felix"])


# ── TAB 1 · INBOX ─────────────────────────────────────────────

with tab_inbox:

    emails = st.session_state.fetched_emails

    if not emails:
        # ── Empty state ───────────────────────────────────────
        if st.session_state.fetch_status == "processed":
            # Emails were fetched then processed — inbox queue is now done
            st.markdown(
                """
                <div style="text-align:center; padding:3.5rem 1rem;">
                    <div style="font-size:3.5rem;">✅</div>
                    <div style="font-size:1rem; margin-top:0.6rem; color:#6b8f71;">
                        <strong>All emails have been archived.</strong><br>
                        Switch to the <strong>Ask Felix</strong> tab to
                        see the full categorization summary.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div style="text-align:center; padding:3.5rem 1rem; color:#bbb;">
                    <div style="font-size:3.5rem;">📭</div>
                    <div style="font-size:1rem; margin-top:0.6rem; color:#999;">
                        Your inbox queue is empty.<br>
                        Press <strong style="color:#6b8f71;">Fetch &amp; Process</strong>
                        in the sidebar to load and archive unread messages.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    else:
        # ── Summary bar ───────────────────────────────────────
        total_emails = len(emails)
        total_saved  = len(st.session_state.saved_indices)
        pending      = total_emails - total_saved

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Fetched",  total_emails)
        col_b.metric("Saved",    total_saved)
        col_c.metric("Pending",  pending)

        st.caption(
            f"Fetched at {st.session_state.fetch_time} · "
            "Use the dropdowns and Save buttons below, or ask Felix in the "
            "**Ask Felix** tab to categorize and save everything at once."
        )
        st.markdown("")

        # ── One expander per email ────────────────────────────
        for i, em in enumerate(emails):
            sender_name  = extract_sender_name(em["from"])
            already_saved = i in st.session_state.saved_indices

            # Expander label — show ✓ prefix if already saved
            label_prefix = "✅" if already_saved else "📧"
            expander_label = f"{label_prefix} **{sender_name}** — {em['subject']}"

            with st.expander(expander_label, expanded=not already_saved):

                # ── Top row: meta + badge ──────────────────────
                col_meta, col_badge = st.columns([3, 1])

                with col_meta:
                    st.markdown(
                        f"<div class='email-meta'>📅 &nbsp;{em['date']}</div>"
                        f"<div class='email-meta'>✉️ &nbsp;{em['from']}</div>",
                        unsafe_allow_html=True
                    )

                with col_badge:
                    if already_saved:
                        st.markdown(
                            "<span class='badge badge-saved'>✓ Saved</span>",
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            "<span class='badge badge-pending'>Pending Review</span>",
                            unsafe_allow_html=True
                        )

                # ── Body preview ──────────────────────────────
                body_preview = em["body"][:300].replace("\n", " ")
                if len(em["body"]) > 300:
                    body_preview += "…"
                st.markdown(
                    f"<div class='email-body-preview'>{body_preview}</div>",
                    unsafe_allow_html=True
                )

                # ── Save controls (hidden after saving) ───────
                if not already_saved:
                    st.markdown("---")
                    st.markdown(
                        "<span style='font-size:0.82rem; color:#888;'>"
                        "Review Felix's suggestion, adjust if needed, then save."
                        "</span>",
                        unsafe_allow_html=True
                    )

                    save_col1, save_col2 = st.columns([1, 2])

                    with save_col1:
                        # Category dropdown — defaults to Uncategorized
                        selected_category = st.selectbox(
                            "Category",
                            options=CATEGORIES,
                            index=CATEGORIES.index("Uncategorized"),
                            key=f"cat_{i}",
                        )

                    with save_col2:
                        # Filename input — pre-filled with auto-generated name
                        default_fn = generate_default_filename(
                            em["from"], em["subject"], em["date"]
                        )
                        filename_input = st.text_input(
                            "Filename",
                            value=default_fn,
                            key=f"fn_{i}",
                        )

                    # Save button
                    if st.button("💾  Save to Archive", key=f"save_{i}"):
                        with st.spinner("Saving…"):
                            result = save_email_to_file.invoke({
                                "category": selected_category,
                                "filename": filename_input,
                                "sender":   em["from"],
                                "subject":  em["subject"],
                                "date":     em["date"],
                                "body":     em["body"],
                            })

                        if result.startswith("✓"):
                            st.session_state.saved_indices.add(i)
                            st.session_state.save_results[i] = result
                            st.rerun()   # refresh the card to show ✓ Saved badge
                        else:
                            st.error(result)

                else:
                    # Show the saved confirmation message
                    if i in st.session_state.save_results:
                        st.markdown(
                            f"<div class='save-confirm'>{st.session_state.save_results[i]}</div>",
                            unsafe_allow_html=True
                        )


# ── TAB 2 · CHAT ──────────────────────────────────────────────

with tab_chat:

    # ── Chat history ──────────────────────────────────────────
    for msg in st.session_state.messages:
        role   = msg["role"]
        avatar = "👤" if role == "user" else felix_icon
        with st.chat_message(role, avatar=avatar):
            st.markdown(msg["content"])

    # ── Chat input ────────────────────────────────────────────
    user_input = st.chat_input(
        "Ask Felix to categorize, save, or answer a question…"
    )

    if user_input:
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        reply, updated_messages = chat(st.session_state.messages, user_input)
        st.session_state.messages = updated_messages

        with st.chat_message("assistant", avatar=felix_icon):
            st.markdown(reply)

        # After Felix responds (he may have saved files via tool calls),
        # refresh the page so sidebar counts update automatically.
        st.rerun()
