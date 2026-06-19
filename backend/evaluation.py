# 1. Define 'extract_text' function

import pandas as pd
from pypdf import PdfReader
from docx import Document
import os

def extract_text(file_path):
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        reader = PdfReader(file_path)
        text = ""

        for page in reader.pages:
            if page.extract_text():
                text += page.extract_text()

    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

    elif ext == ".csv":
        df = pd.read_csv(file_path)
        text = df.to_string()

    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)
        text = df.to_string()

    elif ext == ".docx":
        doc = Document(file_path)
        text = "\n".join([p.text for p in doc.paragraphs])

    else:
        raise ValueError("Unsupported file type")

    return text

print("extract_text function defined.") 

# 2. Load document

while True:

    file_path = input("Enter document path: ").strip()

    if os.path.exists(file_path):
        break

    print("File not found. Please try again.")

print(f"Loading file: {file_path}")

text = extract_text(file_path)

print(f"Text extracted successfully. Length: {len(text)}")
# 3. Create 'chunks' using RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_text(text)
print(f"Number of Chunks: {len(chunks)}")

# 4. Create 'embedding_model' and 'embeddings'
from sentence_transformers import SentenceTransformer
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)
embeddings = embedding_model.encode(
    chunks,
    show_progress_bar=False
)
print(f"Embedding Shape: {embeddings.shape}")

# 5. Create 'index' using FAISS
import faiss
import numpy as np
embeddings = np.array(embeddings).astype("float32")
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
print(f"Vectors Stored: {index.ntotal}")

# 6. Gemini Setup and Functions

from google import genai
import time
import os
API_KEY = os.getenv( "AQ.A**********")
client = genai.Client(api_key="AQ.A**********")

# CONTEXT RETRIEVAL

def get_context(question, k=3):

    query_embedding = embedding_model.encode(
        [question]
    ).astype("float32")

    D, I = index.search(query_embedding, k=k)

    if D[0][0] > 5.0:
        return None

    context = ""

    for idx in I[0]:
        context += chunks[idx] + "\n\n"

    return context


# Q/A CHATBOT

def ask_pdf_revised(question):

    context = get_context(question)

    if context is None:
        return "Information not found in the document."

    prompt = f"""
You are a document question answering assistant.

Answer ONLY from the provided context.

Rules:
1. Answer in English only.
2. Maximum 2 sentences.
3. Do not use outside knowledge.
4. If answer is not found, respond exactly:
Information not found in the document.

Context:
{context}

Question:
{question}

Answer:
"""

    try:

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text

    except Exception as e:

        return f"Error: {e}"


# QUESTION PAPER GENERATOR

def generate_question_paper(
    num_mcq,
    num_short,
    num_long
):

    prompt = f"""
You are an exam paper setter.

Generate questions ONLY from the uploaded document.

Create:

1. {num_mcq} Multiple Choice Questions
   - 4 options each

2. {num_short} Short Answer Questions

3. {num_long} Long Answer Questions

Document:
{text}
"""

    try:

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text

    except Exception as e:

        return f"Error generating question paper: {e}"


# GENERATE ANSWERS
def generate_answers(question_paper):

    prompt = f"""
You are an academic assistant.

Answer all questions ONLY using the uploaded document.

Document:
{text}

Question Paper:
{question_paper}

Provide answers for every question.
"""

    try:

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text

    except Exception as e:

        return f"Error generating answers: {e}"
    
# ==========================
# EVALUATE ATTEMPT
# ==========================

def evaluate_attempt(
    question_paper,
    student_answers
):

    prompt = f"""
You are an examiner.

Evaluate the student's answers ONLY using the uploaded document.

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

Evaluation:
"""

    try:

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text

    except Exception as e:

        return f"Evaluation error: {e}"


print("Functions loaded successfully.")

# 7. MAIN MENU

print("\nDocument processed successfully!")

while True:

    print("\n================================")
    print("DOCUMENT ASSISTANT")
    print("================================")
    print("1. Q/A Chatbot")
    print("2. Question Paper Generator & Evaluation")
    print("3. Exit")

    choice = input("\nEnter your choice: ").strip()

# Q/A CHATBOT

    if choice == "1":

        print("\nQ/A Chatbot Mode")
        print("Type 'back' to return to main menu.")

        while True:

            query = input("\nAsk a question: ")

            if query.lower().strip() == "back":
                break

            response = ask_pdf_revised(query)

            print("\nAnswer:")
            print(response)

# QUESTION PAPER GENERATOR

    elif choice == "2":

        try:

            print("\nQuestion Paper Generator Mode")

            num_mcq = int(input("Number of MCQs: "))
            num_short = int(input("Number of Short Questions: "))
            num_long = int(input("Number of Long Questions: "))

            print("\nGenerating Question Paper...\n")

            generated_paper = generate_question_paper(
                num_mcq,
                num_short,
                num_long
            )

            print(generated_paper)

            need_answers = input(
                "\nDo you need answers? (Y/N): "
            ).strip().upper()

            if need_answers == "Y":

                answers = generate_answers(
                    generated_paper
                )

                print("\n===== ANSWERS =====\n")
                print(answers)

            attempt = input(
                "\nDo you want to attempt the questions? (Y/N): "
            ).strip().upper()

            if attempt == "Y":

                print(
                    "\nEnter all your answers below."
                )

                student_answers = input(
                    "\nYour Answers:\n"
                )

                result = evaluate_attempt(
                    generated_paper,
                    student_answers
                )

                print(
                    "\n===== EVALUATION RESULT =====\n"
                )

                print(result)

        except ValueError:

            print(
                "Please enter valid numbers."
            )

# EXIT

    elif choice == "3":

        print("\nSession ended.")
        break

    else:

        print("\nInvalid choice. Please try again.")