# app_simple.py
import os
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from redis import Redis

# Load environment variables from .env file
load_dotenv()

# --- Configuration ---
GAIA_NODE_URL = os.getenv("GAIA_NODE_URL") # e.g., http://localhost:8080/v1
GAIA_API_KEY = os.getenv("GAIA_API_KEY")
GAIA_MODEL_NAME = os.getenv("GAIA_MODEL_NAME") # e.g., llama3b
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379") # Defaults to local Redis

if not all([GAIA_NODE_URL, GAIA_API_KEY, GAIA_MODEL_NAME]):
    st.error("Please set GAIA_NODE_URL, GAIA_API_KEY, and GAIA_MODEL_NAME in your .env file.")
    st.stop()

# --- Initialize Services ---
try:
    # Initialize Gaia-compatible LLM and Embeddings
    llm = ChatOpenAI(
        model=GAIA_MODEL_NAME,
        api_key=GAIA_API_KEY,
        base_url=GAIA_NODE_URL,
        temperature=0.7,
    )
    embeddings_model = OpenAIEmbeddings(
        model="text-embedding-ada-002", # Embedding model name is often fixed
        api_key=GAIA_API_KEY,
        base_url=GAIA_NODE_URL,
    )

    # Initialize Redis client
    redis_client = Redis.from_url(REDIS_URL, decode_responses=True)
    redis_client.ping() # Test connection
    st.sidebar.success("Connected to Gaia Node and Redis!")
except Exception as e:
    st.error(f"Failed to initialize services: {e}")
    st.stop()

# --- Redis Helper Functions ---
def store_in_redis(key: str, value: str):
    """Stores a key-value pair in Redis."""
    try:
        redis_client.set(key, value)
        return True
    except Exception as e:
        st.error(f"Error storing in Redis: {e}")
        return False

def retrieve_from_redis(key: str) -> str:
    """Retrieves a value by key from Redis."""
    try:
        value = redis_client.get(key)
        return value if value is not None else ""
    except Exception as e:
        st.error(f"Error retrieving from Redis: {e}")
        return ""

# --- Streamlit App UI ---
st.title("🤖 Gaia Node & Redis Demo")
st.markdown(
    "This app uses your **Gaia Node** for AI tasks and **Redis** for fast storage/retrieval."
)

# Sidebar for Redis interaction
with st.sidebar:
    st.header("💾 Redis Store")
    redis_key = st.text_input("Key", value="demo_key")
    redis_value = st.text_area("Value to Store", value=f"Hello from Gaia & Redis! {datetime.now()}")
    if st.button("Store in Redis"):
        if store_in_redis(redis_key, redis_value):
            st.success(f"Stored '{redis_key}' in Redis!")
    
    if st.button("Retrieve from Redis"):
        retrieved_val = retrieve_from_redis(redis_key)
        if retrieved_val:
            st.session_state.redis_retrieved = retrieved_val
            st.success(f"Retrieved value for '{redis_key}':")
        else:
            st.warning(f"Key '{redis_key}' not found in Redis.")
    
    if "redis_retrieved" in st.session_state:
        st.text_area("Retrieved Value:", value=st.session_state.redis_retrieved, height=100)

# Main Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "How can I help you today using the Gaia node?"}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask the Gaia Node..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking with Gaia..."):
            try:
                # Use the Gaia Node LLM via LangChain
                response = llm.invoke(st.session_state.messages)
                response_content = response.content
                st.markdown(response_content)
                st.session_state.messages.append({"role": "assistant", "content": response_content})
            except Exception as e:
                st.error(f"Error calling Gaia Node: {e}")

# Optional: Embedding demonstration
st.divider()
st.header("📝 Embedding Example")
input_text = st.text_input("Enter text to embed using Gaia Node:")
if st.button("Get Embedding"):
    if input_text:
        with st.spinner("Generating embedding..."):
            try:
                embedding_vector = embeddings_model.embed_query(input_text)
                st.success("Embedding generated!")
                st.write(f"Length of embedding vector: {len(embedding_vector)}")
                # Optionally store the embedding vector in Redis as a JSON string if needed
                # import json
                # store_in_redis(f"embedding:{hash(input_text)}", json.dumps(embedding_vector))
            except Exception as e:
                st.error(f"Error generating embedding: {e}")
    else:
        st.warning("Please enter some text first.")