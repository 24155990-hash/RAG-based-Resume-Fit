from pathlib import Path

import streamlit as st

from rag import DocumentStore, answer_question, clean_text, extract_pdf_text
from scoring import analyse, extract_requirements

SAMPLE = Path(__file__).parent / "sample"
ACTIONS = {
    "Better summary": "Write a better resume summary for this job using only facts in my resume.",
    "Improve projects": "Improve my project descriptions for this job without adding new facts.",
    "Stronger bullets": "Rewrite my weakest resume bullet points to be stronger.",
    "Highlight skills": "How should I highlight my relevant skills for this job?",
    "Missing skills": "How can I honestly demonstrate the skills not shown in my resume?",
}

st.set_page_config(page_title="ResumeFit", page_icon="📄", layout="wide")
st.title("📄 ResumeFit")
st.caption("Compare your resume with a job description, then ask grounded questions about both. "
           "Files are processed in memory and are not saved.")

left, right = st.columns(2)
upload = left.file_uploader("Resume (PDF)", type="pdf")
use_sample = left.checkbox("Use the fictional sample resume and job")
default_job = (SAMPLE / "sample_job.txt").read_text(encoding="utf-8") if use_sample else ""
job = right.text_area("Job description", value=default_job, height=220, max_chars=15000)

if st.button("Analyse", type="primary"):
    if not upload and not use_sample:
        st.error("Upload a resume PDF or tick the sample option.")
    elif len(job.strip()) < 50:
        st.error("Paste a job description of at least 50 characters.")
    else:
        try:
            with st.spinner("Analysing. The first run downloads the embedding model."):
                data = upload.getvalue() if upload else (SAMPLE / "sample_resume.pdf").read_bytes()
                resume_text = extract_pdf_text(data)
                job_text = clean_text(job)
                if "store" in st.session_state:
                    st.session_state.store.delete()
                store = DocumentStore(resume_text, job_text)
                matches = [store.search(item["text"], "resume", 1)[0] for item in extract_requirements(job_text)]
                st.session_state.update(store=store, result=analyse(resume_text, job_text, matches), history=[])
        except ValueError as error:
            st.error(str(error))
        except Exception:
            st.error("Analysis failed. Check your internet connection for the first model download, then retry.")

if "result" in st.session_state:
    result = st.session_state.result
    st.divider()
    first, second, third = st.columns(3)
    first.metric("Compatibility score", f"{result['score']}/100")
    second.metric("Skill coverage", "n/a" if result["skill_coverage"] is None else f"{result['skill_coverage']}%")
    third.metric("Semantic coverage", f"{result['semantic_coverage']}%")
    st.progress(result["score"] / 100)
    st.caption("70% weighted skill coverage + 30% semantic similarity. This is not a hiring probability.")
    matched, absent = st.columns(2)
    matched.subheader("✅ Matching skills")
    matched.write(", ".join(result["matching"]) or "None detected")
    absent.subheader("⚠️ Missing: not demonstrated")
    absent.write(", ".join(result["missing"]) or "None detected")
    st.subheader("Relevant experience found")
    for item in result["evidence"]:
        with st.expander(item["requirement"]):
            st.text(item["evidence"])
    st.subheader("Requirements not clearly demonstrated")
    st.markdown("\n".join(f"- {gap}" for gap in result["gaps"]) or "None")
    st.subheader("Suggestions")
    st.markdown("\n".join(f"- {tip}" for tip in result["suggestions"]) or "No rule-based suggestions.")

    st.divider()
    st.subheader("💬 Chat and resume improvement")
    chosen = None
    for column, (label, prompt) in zip(st.columns(len(ACTIONS)), ACTIONS.items()):
        if column.button(label, use_container_width=True):
            chosen = prompt
    for message in st.session_state.history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Retrieved evidence"):
                    for source, text in message["sources"]:
                        st.caption(source)
                        st.text(text)
    question = st.chat_input("Ask about your resume or the job", max_chars=1000) or chosen
    if question:
        if not st.session_state.store.is_alive():
            st.warning("Your session data expired. Click Analyse again.")
        else:
            try:
                with st.spinner("Thinking. Local models can take a minute."):
                    reply, sources = answer_question(st.session_state.store, question, st.session_state.history, result)
                st.session_state.history += [{"role": "user", "content": question},
                                             {"role": "assistant", "content": reply, "sources": sources}]
                st.rerun()
            except Exception:
                st.error("The language model did not respond. Make sure Ollama is running and run: ollama pull llama3.2:3b")
