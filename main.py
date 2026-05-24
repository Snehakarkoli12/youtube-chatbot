import streamlit as st
import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# --- INITIAL SETUP ---
load_dotenv()
st.set_page_config(page_title="YouTube Transcript Chatbot", page_icon="📺")
st.title("📺 Chat with YouTube Video")

# --- FUNCTIONS ---
def get_video_id(url):
    """Extracts the video ID from various YouTube URL formats."""
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    elif "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]
    return None

@st.cache_resource # Prevents re-loading embeddings and re-processing the same video
@st.cache_resource
def process_video(video_url):
    video_id = get_video_id(video_url)
    if not video_id:
        # Return two values: (None, Error Message)
        return None, "Invalid YouTube URL. Please check the link."
    
    try:
        # 1. Fetch Transcript
        # Using the standard method
        transcript_list = YouTubeTranscriptApi().fetch(video_id)
        full_text = " ".join([getattr(entry, 'text', "") for entry in transcript_list])
        
        if not full_text:
            return None, "Transcript is empty or could not be parsed."
        
        # 2. Split Text
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([full_text])
        
        # 3. Create Vector Store
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vector_store = FAISS.from_documents(chunks, embeddings)
        
        return vector_store, None  # Success!
        
    except Exception as e:
        # Catch-all for API errors, disabled captions, etc.
        return None, f"Analysis failed: {str(e)}"

# --- SIDEBAR / INPUT ---
with st.sidebar:
    st.header("Setup")
    yt_url = st.text_input("Enter YouTube Video URL:")
    process_button = st.button("Process Video")

# --- SESSION STATE ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# --- MAIN LOGIC ---
if process_button and yt_url:
    with st.spinner("Processing transcript..."):
        vector_store, error = process_video(yt_url)
        if error:
            st.error(f"Error: {error}")
        else:
            st.session_state.vector_store = vector_store
            st.success("Video processed! You can now ask questions.")

if st.session_state.vector_store:
    # Build the Chain
    retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 3})
    
    llm = ChatOpenAI(
        model="openai/gpt-oss-20b:free",
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0.3
    )
    
    template = """
    You are a helpful assistant that answers questions based ONLY on the provided video transcript.
    Context: {context}
    Question: {question}
    Answer:
    """
    prompt = ChatPromptTemplate.from_template(template)
    
    chain = (
        {"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)), 
         "question": RunnablePassthrough()}
        | prompt 
        | llm 
        | StrOutputParser()
    )

    # Display Chat Interface
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if user_input := st.chat_input("Ask something about the video..."):
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = chain.invoke(user_input)
                st.markdown(response)
        
        st.session_state.chat_history.append({"role": "assistant", "content": response})
else:
    st.info("Please enter a YouTube URL in the sidebar to get started.")