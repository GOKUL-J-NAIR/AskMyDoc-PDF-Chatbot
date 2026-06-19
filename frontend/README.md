# Document Assistant — Streamlit Frontend

A web-based frontend for the Document Assistant project that replaces the CLI menu with an interactive Streamlit interface.

## Features

- **📁 Drag-and-drop upload** — supports PDF, TXT, CSV, XLSX, and DOCX
- **💬 Q/A Chatbot** — retrieval-augmented Q&A using FAISS + Gemini
- **📝 Question Paper Generator** — auto-generate MCQs, short & long questions
- **📖 Answer Key Generator** — generate answers from the uploaded document
- **🎯 Evaluation Engine** — evaluate student answers with marks, feedback, and overall score
- **⬇️ Download results** — export question papers, answer keys, and evaluations as text files

## Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the app**
   ```bash
   streamlit run app.py
   ```

3. **Open your browser** at `http://localhost:8501`

## Usage

1. Enter your **Gemini API Key** in the sidebar.
2. Upload a document and click **Process Document**.
3. Switch between the **Q/A Chatbot** and **Question Paper & Evaluation** tabs to use the tools.

## Notes

- The embedding model (`all-MiniLM-L6-v2`) is cached so it only loads once.
- Document state (text, chunks, FAISS index, chat history) is preserved across interactions until you upload a new file.
