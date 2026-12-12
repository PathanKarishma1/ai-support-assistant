import streamlit as st

import rag

st.set_page_config(page_title="AI Support Assistant", page_icon="💬")
st.title("💬 AI Customer Support Assistant")
st.caption("Answers come only from the uploaded company documents.")


@st.cache_resource(show_spinner="Loading the knowledge base (first start only)...")
def bootstrap():
    """On a fresh install the vector database is empty: index the PDFs in data/ once."""
    if rag.get_collection().count() == 0 and any(rag.DATA_DIR.glob("*.pdf")):
        rag.ingest_all()
    return True


bootstrap()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---- Sidebar: upload + ingest ----
with st.sidebar:
    st.header("Knowledge base")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Process documents") and uploads:
        with st.spinner("Chunking and embedding..."):
            for f in uploads:
                path = rag.DATA_DIR / f.name
                path.write_bytes(f.getbuffer())
                n = rag.ingest_pdf(path)
                st.success(f"{f.name}: {n} chunks indexed")
    st.write(f"Chunks in database: **{rag.get_collection().count()}**")
    st.caption(f"Search mode: {rag.SEARCH_MODE}")

    st.divider()
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    if st.button("Reset knowledge base"):
        rag.reset_collection()
        st.session_state.messages = []
        st.rerun()

# ---- Chat ----
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(f"**{s['source']}**, page {s['page']} (similarity {s['score']})")
                    st.caption(s["text"])

question = st.chat_input("Ask a question, e.g. 'What is the refund policy?'")
if question:
    # history = messages BEFORE this question, used to understand follow-ups
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            reply, sources, standalone = rag.answer(question, history)
        st.markdown(reply)
        if standalone != question:
            st.caption(f"Understood as: {standalone}")
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"**{s['source']}**, page {s['page']} (similarity {s['score']})")
                    st.caption(s["text"])
    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )
