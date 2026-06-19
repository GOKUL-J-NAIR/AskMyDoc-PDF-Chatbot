import streamlit as st
import os
import time
import pandas as pd
import numpy as np
from pypdf import PdfReader
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
from google import genai

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
st.set_page_config(
    page_title="AskMyDoc",
    page_icon="📄",
    layout="wide"
)

# ------------------------------------------------------------------
# Cached Resources
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

# ------------------------------------------------------------------
# Text Extraction (works with UploadedFile objects)
# ------------------------------------------------------------------
def extract_text_from_file(file_obj, file_name):
    ext = os.path.splitext(file_name)[1].lower()
    file_obj.seek(0)

    if ext == ".pdf":
        reader = PdfReader(file_obj)
        text = ""
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
        return text

    elif ext == ".txt":
        return file_obj.read().decode("utf-8")

    elif ext == ".csv":
        df = pd.read_csv(file_obj)
        return df.to_string()

    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(file_obj)
        return df.to_string()

    elif ext == ".docx":
        doc = Document(file_obj)
        return "\n".join([p.text for p in doc.paragraphs])

    else:
        raise ValueError(f"Unsupported file type: {ext}")

# ------------------------------------------------------------------
# Context Retrieval
# ------------------------------------------------------------------
def get_context(question, embedding_model, index, chunks, k=3):
    query_embedding = embedding_model.encode([question]).astype("float32")
    D, I = index.search(query_embedding, k=k)
    if D[0][0] > 5.0:
        return None
    context = ""
    for idx in I[0]:
        context += chunks[idx] + "\n\n"
    return context

# ------------------------------------------------------------------
# Gemini-powered Functions
# ------------------------------------------------------------------
def ask_pdf_revised(question, client, embedding_model, index, chunks):
    context = get_context(question, embedding_model, index, chunks)
    if context is None:
        return "Information not found in the document."

    prompt = f"""You are a document question answering assistant. Answer ONLY from the provided context.
Rules:
1. Answer in English only.
2. Maximum 2 sentences.
3. Do not use outside knowledge.
4. If answer is not found, respond exactly: Information not found in the document.

Context:
{context}

Question:
{question}

Answer:"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Error: {e}"


def generate_question_paper(num_mcq, num_short, num_long, text, client):
    prompt = f"""You are an exam paper setter. Generate questions ONLY from the uploaded document.
Create:
1. {num_mcq} Multiple Choice Questions
   - 4 options each
2. {num_short} Short Answer Questions
3. {num_long} Long Answer Questions

Document:
{text}"""
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Error generating question paper: {e}"


def generate_answers(question_paper, text, client):
    prompt = f"""You are an academic assistant. Answer all questions ONLY using the uploaded document.

Document:
{text}

Question Paper:
{question_paper}

Provide answers for every question."""
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Error generating answers: {e}"


def evaluate_attempt(question_paper, student_answers, text, client):
    prompt = f"""You are an examiner. Evaluate the student's answers ONLY using the uploaded document.

Document:
{text}

Question Paper:
{question_paper}

Student Answers:
{student_answers}

Instructions:
1. Compare the student's answers with the document content.
2. For each answer provide:
   - Marks Awarded
   - Correct Answer
   - Feedback
3. Calculate:
   - Total Score
   - Percentage
4. Provide Overall Feedback at the end.

Evaluation:"""
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Evaluation error: {e}"


# ------------------------------------------------------------------
# Session State Initialization
# ------------------------------------------------------------------
def init_session_state():
    defaults = {
        "processed": False,
        "text": "",
        "chunks": [],
        "embeddings": None,
        "index": None,
        "client": None,
        "question_paper": "",
        "paper_generated": False,
        "answers": "",
        "answers_generated": False,
        "messages": [],
        "api_key": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session_state()

# ------------------------------------------------------------------
# Sidebar: Only API Key
# ------------------------------------------------------------------
with st.sidebar:
    st.title("📄AskMyDoc")
    st.header("Configuration")
    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="Paste your Gemini API key",
        value=st.session_state.api_key
    )
    if api_key:
        st.session_state.api_key = api_key

    if st.session_state.processed:
        st.divider()
        st.success("✅ Document Ready")
        st.caption(f"Text length: {len(st.session_state.text):,} chars")
        st.caption(f"Chunks: {len(st.session_state.chunks)}")
        st.caption(f"Vectors: {st.session_state.index.ntotal}")

# ------------------------------------------------------------------
# Main UI
# ------------------------------------------------------------------
st.title("AskMyDoc")

if not st.session_state.processed:
    # ------------------------------------------------------------------
    # Document Upload Section (Main Area)
    # ------------------------------------------------------------------
    st.header("📁 Upload Document")
    st.markdown(
        "Supported formats: **PDF**, **TXT**, **CSV**, **XLSX/XLS**, **DOCX**"
    )

    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "txt", "csv", "xlsx", "xls", "docx"],
        label_visibility="collapsed"
    )

    process_btn = st.button(
        "🚀 Process Document",
        use_container_width=True,
        type="primary",
        disabled=(uploaded_file is None)
    )

    if process_btn:
        if not st.session_state.api_key:
            st.error("Please enter your Gemini API Key in the sidebar first.")
        elif not uploaded_file:
            st.error("Please upload a document first.")
        else:
            with st.spinner("Processing document... please wait."):
                try:
                    # 1. Init Gemini client
                    st.session_state.client = genai.Client(
                        api_key=st.session_state.api_key
                    )

                    # 2. Extract text
                    text = extract_text_from_file(
                        uploaded_file, uploaded_file.name
                    )
                    st.session_state.text = text

                    # 3. Chunk
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )
                    chunks = splitter.split_text(text)
                    st.session_state.chunks = chunks

                    # 4. Embed
                    model = load_embedding_model()
                    embeddings = model.encode(
                        chunks, show_progress_bar=False
                    )
                    embeddings = np.array(embeddings).astype("float32")
                    st.session_state.embeddings = embeddings

                    # 5. FAISS index
                    dimension = embeddings.shape[1]
                    index = faiss.IndexFlatL2(dimension)
                    index.add(embeddings)
                    st.session_state.index = index

                    # 6. Reset downstream state
                    st.session_state.paper_generated = False
                    st.session_state.question_paper = ""
                    st.session_state.answers = ""
                    st.session_state.answers_generated = False
                    st.session_state.messages = []
                    st.session_state.processed = True

                    st.success("Document processed successfully!")
                    time.sleep(0.5)
                    st.rerun()
                except Exception as e:
                    st.error(f"Error processing document: {str(e)}")

    st.stop()

# ------------------------------------------------------------------
# Processed State: Show Tabs
# ------------------------------------------------------------------

# Ensure client is alive
if st.session_state.client is None and st.session_state.api_key:
    st.session_state.client = genai.Client(
        api_key=st.session_state.api_key
    )

if st.session_state.client is None:
    st.error(
        "Gemini client not initialized. "
        "Please re-enter your API key in the sidebar and refresh."
    )
    st.stop()

# ------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------
tab1, tab2 = st.tabs(["💬 Q/A Chatbot", "📝 Question Paper & Evaluation"])

# ---------------------------
# Tab 1: Q/A Chatbot
# ---------------------------
with tab1:
    st.header("Chat with your Document")
    st.caption(
        "Ask questions based strictly on the uploaded document content."
    )

    if st.button("🧹 Clear Chat", key="clear_chat"):
        st.session_state.messages = []
        st.rerun()

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask a question..."):
        # User message
        st.session_state.messages.append(
            {"role": "user", "content": prompt}
        )
        with st.chat_message("user"):
            st.markdown(prompt)

        # Assistant response
        with st.chat_message("assistant"):
            with st.spinner(
                "Searching document and generating answer..."
            ):
                response = ask_pdf_revised(
                    prompt,
                    st.session_state.client,
                    load_embedding_model(),
                    st.session_state.index,
                    st.session_state.chunks,
                )
                st.markdown(response)
                st.session_state.messages.append(
                    {"role": "assistant", "content": response}
                )

# ---------------------------
# Tab 2: Question Paper & Evaluation
# ---------------------------
with tab2:
    st.header("Question Paper Generator")

    col1, col2, col3 = st.columns(3)
    with col1:
        num_mcq = st.number_input(
            "MCQs", min_value=0, value=5, step=1, key="num_mcq"
        )
    with col2:
        num_short = st.number_input(
            "Short Questions", min_value=0, value=3, step=1, key="num_short"
        )
    with col3:
        num_long = st.number_input(
            "Long Questions", min_value=0, value=2, step=1, key="num_long"
        )

    if st.button(
        "Generate Question Paper",
        key="gen_paper",
        use_container_width=True,
        type="primary"
    ):
        with st.spinner("Generating question paper..."):
            paper = generate_question_paper(
                num_mcq,
                num_short,
                num_long,
                st.session_state.text,
                st.session_state.client,
            )
            st.session_state.question_paper = paper
            st.session_state.paper_generated = True
            st.session_state.answers_generated = False
            st.session_state.answers = ""

    if st.session_state.paper_generated:
        st.subheader("Generated Question Paper")
        st.markdown(st.session_state.question_paper)

        st.download_button(
            "⬇️ Download Question Paper",
            st.session_state.question_paper,
            file_name="question_paper.txt",
            mime="text/plain",
            key="dl_paper"
        )

        if st.button(
            "📖 Generate Answer Key",
            key="gen_ans",
            use_container_width=True
        ):
            with st.spinner("Generating answers..."):
                answers = generate_answers(
                    st.session_state.question_paper,
                    st.session_state.text,
                    st.session_state.client,
                )
                st.session_state.answers = answers
                st.session_state.answers_generated = True

        if st.session_state.answers_generated:
            st.subheader("Answer Key")
            st.markdown(st.session_state.answers)
            st.download_button(
                "⬇️ Download Answer Key",
                st.session_state.answers,
                file_name="answer_key.txt",
                mime="text/plain",
                key="dl_ans"
            )

        st.divider()
        st.header("🎯 Evaluate Student Attempt")

        student_answers = st.text_area(
            "Paste student answers here",
            height=300,
            placeholder="Enter all student answers here..."
        )

        if st.button(
            "Evaluate Attempt",
            key="eval_btn",
            use_container_width=True,
            type="primary"
        ):
            if not student_answers.strip():
                st.warning(
                    "Please enter student answers before evaluating."
                )
            else:
                with st.spinner("Evaluating answers..."):
                    result = evaluate_attempt(
                        st.session_state.question_paper,
                        student_answers,
                        st.session_state.text,
                        st.session_state.client,
                    )
                    st.subheader("Evaluation Result")
                    st.markdown(result)
                    st.download_button(
                        "⬇️ Download Evaluation",
                        result,
                        file_name="evaluation_result.txt",
                        mime="text/plain",
                        key="dl_eval"
                    )
