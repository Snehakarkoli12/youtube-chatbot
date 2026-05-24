# 📺 YouTube Transcript Chatbot | RAG Application using LangChain, FAISS & GPT-OSS-20B

An AI-powered chatbot that allows users to ask questions about YouTube videos. The application extracts a video's transcript, converts it into vector embeddings, stores it in a FAISS vector database, and uses Retrieval-Augmented Generation (RAG) to generate answers grounded in the video's content.

---

## 🚀 Features

- Extracts transcripts from YouTube videos.
- Supports both standard YouTube URLs and shortened URLs.
- Splits transcripts into manageable chunks.
- Generates embeddings using Hugging Face sentence transformers.
- Stores embeddings in a FAISS vector database.
- Retrieves the most relevant transcript chunks for each query.
- Generates context-aware responses using GPT-OSS-20B via OpenRouter.
- Interactive chat interface built with Streamlit.
- Session-based chat history.
- Cached processing for faster repeated queries.

---

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- Hugging Face Embeddings
- FAISS
- OpenRouter API
- GPT-OSS-20B
- YouTube Transcript API

---

## 📂 Project Workflow

```text
YouTube URL
      │
      ▼
Transcript Extraction
      │
      ▼
Text Chunking
      │
      ▼
Embedding Generation
      │
      ▼
FAISS Vector Store
      │
      ▼
User Question
      │
      ▼
Similarity Search
      │
      ▼
Relevant Transcript Chunks
      │
      ▼
GPT-OSS-20B
      │
      ▼
Answer
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/youtube-transcript-chatbot.git

cd youtube-transcript-chatbot
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows

```bash
venv\Scripts\activate
```

Linux / Mac

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file:

```env
OPENAI_API_KEY=your_openrouter_api_key
```

---

## ▶️ Run Application

```bash
streamlit run app.py
```

---





## 🧠 How It Works

1. User enters a YouTube video URL.
2. Transcript is fetched using the YouTube Transcript API.
3. Transcript text is split into chunks.
4. Chunks are converted into embeddings using `all-MiniLM-L6-v2`.
5. Embeddings are stored in a FAISS vector database.
6. User asks a question.
7. Relevant transcript chunks are retrieved.
8. GPT-OSS-20B generates an answer based on the retrieved context.

---

## ⚠️ Limitations

- Works only for videos with available transcripts.
- Optimized for English transcripts.
- Cannot answer questions outside the transcript content.
- Performance depends on transcript quality.

---

## 🔮 Future Improvements

- Support multiple videos.
- Transcript summarization.
- Timestamp-based citations.
- Multi-language support.
- Persistent vector storage.
- Conversation memory.

---

## 👩‍💻 Author

Sneha Karkoli

AI/ML Enthusiast | NLP | RAG Applications | Generative AI
