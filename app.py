# app.py
# Streamlit user interface. All the RAG logic lives in rag_pipeline.py.

import streamlit as st

import config
from rag_pipeline import answer_question, delete_document, ingest_pdf, list_documents

# This must be the first Streamlit command in the script
st.set_page_config(page_title="Document Q&A Chatbot", page_icon="📄", layout="wide")

# ---------- Stop early if the API key is missing ----------
if not config.GEMINI_API_KEY:
    st.error("GEMINI_API_KEY not found. Add it to your .env file (local) or Streamlit Secrets (deployed).")
    st.stop()

# ---------- Session state: chat history survives reruns ----------
if "messages" not in st.session_state:
    st.session_state.messages = []


def render_sources(sources: list[dict]) -> None:
    """Show the retrieved chunks inside an expandable section."""
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)} chunks used)"):
        for number, s in enumerate(sources, start=1):
            st.markdown(f"**Source {number}: {s['source']}, page {s['page']}**  ·  similarity {s['similarity']:.2f}")
            st.text(s["text"])
            if number < len(sources):
                st.divider()


# ======================================================================
# SIDEBAR: upload, document list, clear chat
# ======================================================================
with st.sidebar:
    st.header("📄 Your documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files (text-based, not scanned)",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process uploaded PDFs", type="primary", disabled=not uploaded_files):
        for f in uploaded_files:
            data = f.getvalue()  # the PDF as bytes
            if len(data) > config.MAX_FILE_SIZE_MB * 1024 * 1024:
                st.error(f"{f.name}: file is larger than {config.MAX_FILE_SIZE_MB} MB.")
                continue
            try:
                with st.spinner(f"Processing {f.name} ..."):
                    result = ingest_pdf(f.name, data)
                if result["status"] == "duplicate":
                    st.info(f"{f.name}: already uploaded, skipped.")
                else:
                    st.success(f"{f.name}: added ({result['chunks']} chunks).")
            except ValueError as e:        # bad / empty / scanned / protected PDF
                st.error(f"{f.name}: {e}")
            except RuntimeError as e:      # Gemini API problem
                st.error(f"{f.name}: {e}")
            except Exception as e:         # anything unexpected
                st.error(f"{f.name}: unexpected error: {e}")

    st.divider()

    # Read what is stored AFTER processing, so the list is always up to date
    docs = list_documents()

    if docs:
        st.subheader("Uploaded documents")
        for d in docs:
            col_name, col_delete = st.columns([4, 1])
            col_name.markdown(f"**{d['filename']}**  \n{d['pages']} pages · {d['chunks']} chunks")
            if col_delete.button("🗑", key=f"delete_{d['doc_id']}", help="Delete this document"):
                delete_document(d["doc_id"])
                st.rerun()
    else:
        st.caption("No documents yet.")

    st.divider()
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ======================================================================
# MAIN AREA: title, document filter, chat
# ======================================================================
st.title("📄 Document Q&A Chatbot")
st.caption("Upload PDFs, then ask questions. Answers come only from your documents.")

selected_ids = []
if docs:
    # Build "label -> doc_id"; add a short ID if two files share a name
    label_to_id = {}
    for d in docs:
        label = d["filename"]
        if label in label_to_id:
            label = f"{d['filename']} ({d['doc_id'][:6]})"
        label_to_id[label] = d["doc_id"]

    selected_labels = st.multiselect(
        "Search in",
        options=list(label_to_id.keys()),
        placeholder="All documents",
        help="Leave empty to search all documents.",
    )
    selected_ids = [label_to_id[label] for label in selected_labels]
else:
    st.info("👈 Upload one or more PDFs in the sidebar and click **Process uploaded PDFs** to start.")

# Show the conversation so far
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources"))

# Chat box (disabled until at least one document exists)
question = st.chat_input("Ask a question about your documents...", disabled=not docs)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents..."):
                result = answer_question(question, doc_ids=selected_ids or None)
            answer, sources = result["answer"], result["sources"]
        except (ValueError, RuntimeError) as e:
            answer, sources = f"⚠️ {e}", []
        except Exception as e:
            answer, sources = f"⚠️ Unexpected error: {e}", []

        st.markdown(answer)
        render_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

    