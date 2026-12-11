"""StudyMate - Streamlit web interface.

Run with:  streamlit run app.py
"""
import os
import tempfile

import streamlit as st

from studymate import config
from studymate.agent import StudyAgent
from studymate.ingest import VectorStore
from studymate.llm import ClaudeLLM, LLMError

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "evaluation", "sample_docs")

st.set_page_config(page_title="StudyMate", layout="centered")
st.markdown("""<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2.5rem; max-width: 760px;}
h1, h2, h3 {font-weight: 600; letter-spacing: -0.01em;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_store():
    return VectorStore()


def get_agent():
    if "agent" not in st.session_state:
        st.session_state.agent = StudyAgent(ClaudeLLM(), get_store())
    return st.session_state.agent


store = get_store()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### StudyMate")
    st.caption("Study from your own course files.")
    if not os.getenv("ANTHROPIC_API_KEY"):
        st.warning("ANTHROPIC_API_KEY is not set. Add it to a .env file (see README, step 3).")
    st.caption(f"Model: {config.CLAUDE_MODEL}")

    st.markdown("**Course material**")
    files = st.file_uploader("PDF, TXT or MD files", type=["pdf", "txt", "md"],
                             accept_multiple_files=True)
    if files and st.button("Add to library", type="primary"):
        with st.spinner("Reading and indexing..."):
            total = 0
            for f in files:
                suffix = os.path.splitext(f.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(f.getbuffer())
                total += store.add_file(tmp.name, display_name=f.name)
                os.unlink(tmp.name)
        st.success(f"Added {len(files)} file(s).")
    if st.button("Use sample notes"):
        n = store.add_folder(SAMPLE_DIR)
        st.success("Sample notes added.")

    st.markdown("**Your files**")
    srcs = store.sources()
    st.caption("\n".join(f"- {s}" for s in srcs) if srcs else "No files yet.")
    
    if srcs and st.button("Clear library"):
        store.reset()
        st.rerun()


# ------------------------------------------------------------------ helpers
def show_sources(out, used):
    with st.expander(f"Sources ({len(used)} used)"):
        for sid, chunk in out["sources"].items():
            weight = "**" if sid in used else ""
            st.markdown(f"{weight}[{sid}] {chunk.label()}{weight}")
            st.caption(chunk.text[:600] + ("..." if len(chunk.text) > 600 else ""))


def show_trace(out):
    with st.expander("How this answer was made"):
        for step in out["trace"]:
            st.markdown(f"**{step['step']}**")
            st.json(step["output"], expanded=False)


def run(request, task, **kw):
    if store.count() == 0:
        st.info("Add some course files first, using the sidebar.")
        return None
    try:
        with st.spinner("Reading your notes..."):
            return get_agent().run(request, task=task, **kw)
    except LLMError as e:
        st.error(str(e))
        return None


def verdict_badge(out):
    check = out.get("check") or {}
    if check.get("verdict") == "pass":
        st.caption("Checked against your notes.")
    elif check:
        st.caption("Heads up: the self-check wasn't fully happy with this one. " + (check.get("feedback") or ""))


# ------------------------------------------------------------------ tabs
st.markdown("## StudyMate")
st.caption("Ask, summarize or quiz yourself. Answers come only from your files.")
tab_ask, tab_sum, tab_quiz = st.tabs(["Ask", "Summarize", "Quiz"])

with tab_ask:
    q = st.text_input("Your question",
                      placeholder="e.g. What is the difference between zero-shot and few-shot prompting?")
    if st.button("Ask", key="ask") and q:
        out = run(q, "answer")
        if out:
            r = out["result"]
            if not r:
                st.error("The model's reply could not be read as JSON.")
                st.code(out["raw"])
            else:
                if not r.get("found_in_material", True):
                    st.info("Your notes don't seem to cover this.")
                st.markdown(r.get("answer", ""))
                for p in r.get("key_points", []):
                    st.markdown(f"- {p}")
                st.caption("Sources: " + (", ".join(r.get("citations", [])) or "none"))
                verdict_badge(out)
                show_sources(out, set(r.get("citations", [])))
                show_trace(out)

with tab_sum:
    topic = st.text_input("Topic", placeholder="e.g. Retrieval-Augmented Generation")
    if st.button("Summarize", key="sum") and topic:
        out = run(f"Summarize the course material about: {topic}", "summary")
        if out and out["result"]:
            r = out["result"]
            st.subheader(r.get("title", topic))
            st.write(r.get("summary", ""))
            for kc in r.get("key_concepts", []):
                st.markdown(f"- **{kc.get('term')}**: {kc.get('definition')} `[{kc.get('citation')}]`")
            verdict_badge(out)
            show_sources(out, set(r.get("citations", [])))
            show_trace(out)

with tab_quiz:
    c1, c2 = st.columns([3, 1])
    qt = c1.text_input("Topic", placeholder="e.g. Prompt engineering techniques")
    n = c2.number_input("Questions", 1, 10, 5)
    if st.button("Start quiz", key="quiz") and qt:
        out = run(f"Make a practice quiz about: {qt}", "quiz", quiz_size=int(n))
        if out and out["result"]:
            st.session_state.quiz_out = out
    if "quiz_out" in st.session_state:
        out = st.session_state.quiz_out
        questions = out["result"].get("questions", [])
        with st.form("quiz_form"):
            picks = []
            for i, qq in enumerate(questions):
                picks.append(st.radio(f"**Q{i + 1}. {qq['question']}**", qq["options"],
                                      index=None, key=f"q{i}"))
            submitted = st.form_submit_button("Check my answers")
        if submitted:
            score = 0
            for i, (qq, pick) in enumerate(zip(questions, picks)):
                correct = qq["options"][qq["answer_index"]]
                ok = pick == correct
                score += ok
                st.markdown(f"**Q{i + 1}** {'correct' if ok else 'not quite'}. Answer: *{correct}*. "
                            f"{qq.get('explanation', '')} `[{qq.get('citation')}]`")
            st.metric("Score", f"{score} / {len(questions)}")
        verdict_badge(out)
        show_sources(out, {qq.get("citation") for qq in questions})
        show_trace(out)
