from flask import Flask, render_template, jsonify, request
from dotenv import load_dotenv
import os

from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.memory import ConversationBufferMemory
from typing import Optional
from src.helper import download_embeddings
from src.prompt import prompt
import tempfile
from src.report_prompt import report_prompt
from src.helper import extract_text_from_pdf,is_likely_medical_text


# --------------------------------------------------
# ENV SETUP
# --------------------------------------------------
load_dotenv()

app = Flask(__name__)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

# --------------------------------------------------
# VECTOR STORE & RETRIEVER
# --------------------------------------------------
embeddings = download_embeddings()

index_name = "medical-chatbot"

docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# --------------------------------------------------
# LLM
# --------------------------------------------------
chatModel = ChatGoogleGenerativeAI(
    model="gemini-flash-latest",
    temperature=0.3,
    max_retries=2
)

# --------------------------------------------------
# MEMORY (STEP 2)
# --------------------------------------------------
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# --------------------------------------------------
# RAG CHAIN
# --------------------------------------------------
question_answer_chain = create_stuff_documents_chain(
    chatModel,
    prompt
)

rag_chain = create_retrieval_chain(
    retriever,
    question_answer_chain
)

# --------------------------------------------------
# MEDICAL SAFETY GUARDRAILS (STEP 3)
# --------------------------------------------------
DANGEROUS_KEYWORDS = [
    "dosage", "dose", "how much", "how many",
    "stop medicine", "start medicine",
    "prescribe", "prescription",
    "diagnose", "diagnosis",
    "treatment for me",
    "emergency", "immediately"
]

def is_medically_unsafe(text: str) -> bool:
    text = text.lower()
    return any(keyword in text for keyword in DANGEROUS_KEYWORDS)

MAX_MEMORY_MESSAGES = 6  # 3 user + 3 AI messages

def trim_memory():
    """
    Keep only the last MAX_MEMORY_MESSAGES in memory.
    Prevents old context pollution.
    """
    messages = memory.chat_memory.messages
    if len(messages) > MAX_MEMORY_MESSAGES:
        memory.chat_memory.messages = messages[-MAX_MEMORY_MESSAGES:]



# --------------------------------------------------
# ROUTES
# --------------------------------------------------
@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/get", methods=["POST"])
def chat():
    msg = request.form.get("msg")

    if not msg:
        return jsonify({
            "answer": "Please enter a message.",
            "type": "error",
            "sources": []
        })

    # ---- SAFETY HARD STOP ----
    if is_medically_unsafe(msg):
        return jsonify({
            "answer": (
                "⚠️ I can provide general medical information only. "
                "For diagnosis, medication, dosage, or urgent concerns, "
                "please consult a licensed healthcare professional."
            ),
            "type": "safety",
            "sources": []
        })

    # ---- RAG INVOCATION ----
    response = rag_chain.invoke({
        "input": msg,
        "chat_history": memory.chat_memory.messages
    })

    retrieved_docs = response.get("context", [])

    # ---- RETRIEVAL QUALITY GUARD ----
    if not retrieved_docs:
        fallback_answer = (
            "I don’t have enough information in my knowledge base to answer this "
            "reliably. Please consult a licensed healthcare professional or ask "
            "about a different topic."
        )

        memory.chat_memory.add_user_message(msg)
        memory.chat_memory.add_ai_message(fallback_answer)
        trim_memory()

        return jsonify({
            "answer": fallback_answer,
            "type": "no_context",
            "sources": []
        })

    # ---- TRUSTED ANSWER ----
    final_answer = response if isinstance(response, str) else response.get("output_text", "")

    memory.chat_memory.add_user_message(msg)
    memory.chat_memory.add_ai_message(final_answer)
    trim_memory()

    return jsonify({
        "answer": final_answer,
        "type": "rag",
        "sources": []
    })
@app.route("/analyze-report", methods=["POST"])
def analyze_report():
    if "file" not in request.files:
        return jsonify({"answer": "No file uploaded."}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"answer": "No selected file."}), 400

    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"answer": "Please upload a PDF file only."}), 400

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp:
        file.save(temp.name)
        pdf_path = temp.name

    try:
        report_text = extract_text_from_pdf(pdf_path)

        if not report_text.strip():
            return jsonify({
                "answer": "Unable to read text from this PDF."
            })

        if not is_likely_medical_text(report_text):
            return jsonify({
                "answer": (
                    "The uploaded PDF does not appear to be a medical or health-related "
                    "report. Please upload a medical report such as lab results, "
                    "hospital discharge summary, or test report."
                )
            })

        chain = create_stuff_documents_chain(
            chatModel,
            report_prompt
        )

        response = chain.invoke({
            "report_text": report_text[:15000]
        })

        final_answer = response if isinstance(response, str) else response.get("output_text", "")

        return jsonify({
            "answer": final_answer,
            "type": "report"
        })

    except Exception as e:
        return jsonify({
            "answer": "Error while analyzing the report. Please try again."
        }), 500

    finally:
        os.remove(pdf_path)


# --------------------------------------------------
# RUN APP
# --------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port)
