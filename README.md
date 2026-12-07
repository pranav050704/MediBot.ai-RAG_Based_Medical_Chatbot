# MediBot.ai 🩺
### An AI-Powered Medical Assistant using Retrieval-Augmented Generation (RAG)

MediBot.ai is an AI-powered medical chatbot designed to provide context-aware responses to medical queries using trusted medical literature. It combines **Retrieval-Augmented Generation (RAG)** with hybrid search techniques to retrieve relevant medical information before generating responses using a Large Language Model (LLM).

The application also supports medical document analysis, allowing users to upload PDF reports and images for AI-assisted summarization and analysis.

> **Disclaimer:** MediBot.ai is an educational project and is not a substitute for professional medical advice, diagnosis, or treatment.

---

## ✨ Features

- **RAG-Based Medical Chatbot:** Generates responses grounded in retrieved medical knowledge rather than relying solely on the LLM's internal knowledge.
- **Hybrid Search:** Combines semantic search using Qdrant with keyword-based retrieval using BM25.
- **Reciprocal Rank Fusion (RRF):** Merges semantic and keyword search rankings to improve document retrieval.
- **Conversational Memory:** Maintains recent conversation history to support contextual follow-up questions.
- **Source Attribution:** Provides source document and page references alongside generated responses.
- **Medical Document Analysis:** Upload PDF reports and images for AI-assisted summarization and analysis.
- **OCR Support:** Extracts text from uploaded images using Tesseract OCR.
- **User Authentication:** Supports username-based login with credentials configured through environment variables.
- **Chat History:** Automatically saves conversations locally.

---

## 🏗️ System Architecture

```text
                 User Query
                     |
                     v
             Streamlit Interface
                     |
                     v
              Query Embedding
                     |
          +----------+----------+
          |                     |
          v                     v
    Semantic Search         BM25 Search
      (Qdrant)             (Keyword-based)
          |                     |
          +----------+----------+
                     |
                     v
          Reciprocal Rank Fusion
                     |
                     v
           Top-K Relevant Chunks
                     |
                     v
            Context Construction
                     |
                     v
             Prompt Engineering
                     |
                     v
              Groq LLM API
                     |
                     v
             Generated Answer
                     |
                     v
          Response + Source Pages
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM Inference | Groq API |
| Language Model | `openai/gpt-oss-120b` |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database | Qdrant |
| Keyword Retrieval | Custom BM25 implementation |
| Hybrid Ranking | Reciprocal Rank Fusion (RRF) |
| Text Splitting | RecursiveCharacterTextSplitter |
| PDF Processing | PyPDF2 |
| Image Processing | Pillow, Pytesseract |
| Environment Management | python-dotenv |

---

## 📂 Project Structure

```text
MediBot-RAG_Based_Medical_Chatbot/
│
├── medibot.py
├── connect_memory_with_llm.py
├── create_memory_for_llm.py
├── requirements.txt
├── .gitignore
├── .env.example
├── README.md
│
├── data/
│   └── [Medical knowledge PDF - added locally]
│
├── vectorstore/
│   └── [Qdrant database - generated locally]
│
└── conversations/
    └── [Locally saved chat histories]
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/pranav050704/MediBot-RAG_Based_Medical_Chatbot.git
cd MediBot-RAG_Based_Medical_Chatbot
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```powershell
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

Add the following:

```env
GROQ_API_KEY=your_groq_api_key

APP_USERS=your_username:your_password
```

Replace the placeholders with your credentials.

### 5. Add the Medical Knowledge Base

Create a `data` folder in the project root and place your permitted medical reference PDF inside it.

**Note:** The medical reference PDF and generated vector database are not included in this repository. You must provide an appropriately licensed source document locally before building the index.

### 6. Build the Vector Database

Run:

```bash
python create_memory_for_llm.py
```

This processes the medical PDF, splits the extracted text into chunks, generates embeddings and stores them in the local Qdrant database.

### 7. Run the Application

```bash
streamlit run medibot.py
```

Open the local Streamlit URL displayed in your terminal and log in using the credentials configured in `.env`.

---

## 🔍 How Retrieval Works

MediBot.ai uses a hybrid retrieval pipeline to identify relevant medical information.

**1. Semantic Search**

The user's query is converted into an embedding using `all-MiniLM-L6-v2`. Qdrant retrieves semantically similar document chunks using vector similarity.

**2. Keyword Search (BM25)**

A custom BM25 implementation identifies relevant chunks based on keyword matching and term frequency.

**3. Reciprocal Rank Fusion (RRF)**

The rankings from both retrieval methods are combined using:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

Where:
- \(d\) represents a document.
- \(R\) represents the retrieval systems.
- \(rank_r(d)\) is the rank of document \(d\) in retrieval system \(r\).
- \(k\) is a ranking constant (60 in this implementation).

**4. Context Construction**

The top-ranked document chunks are combined with their source and page information.

**5. LLM Response Generation**

The retrieved context, recent conversation history and user query are passed to the Groq-hosted LLM to generate a context-grounded response.

---

## 📄 Document Analysis

Apart from chatbot functionality, MediBot.ai provides a separate Document Analysis mode.

Supported formats:
- PDF documents
- PNG images
- JPG/JPEG images

The application extracts document text and uses the LLM to generate:
- A concise document summary.
- Important or potentially abnormal findings.
- Questions that users may discuss with their healthcare professionals.

For image-based documents, Tesseract OCR is used to extract text.

**OCR prerequisite:** Install the Tesseract OCR application separately and ensure its executable is accessible to Pytesseract.

---

## 🔐 Security and Privacy

- API keys and login credentials are stored in environment variables.
- `.env` files are excluded from version control.
- Conversation histories and vector databases are stored locally.
- Uploaded documents are processed locally by the application before text is sent to the configured LLM API.

**Note:** The current authentication implementation is intended for a project demonstration, not production deployment. Password hashing, stronger session management and additional privacy controls would be required for production use.

---

## 🚀 Future Improvements

- Cross-encoder-based reranking for improved retrieval relevance.
- Retrieval evaluation using a benchmark question-answer dataset.
- Improved context management and token optimization.
- Enhanced document parsing and OCR capabilities.
- Stronger authentication and user-level data protection.
- Improved user interface and deployment.

---

## 👨‍💻 Author

**Pranav Makwana**

GitHub: [@pranav050704](https://github.com/pranav050704)

---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback.
