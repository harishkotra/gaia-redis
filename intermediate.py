import hashlib
import json
import os
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from redis import Redis

# Load environment variables
load_dotenv()

# --- Configuration ---
GAIA_NODE_URL = os.getenv("GAIA_NODE_URL")
GAIA_API_KEY = os.getenv("GAIA_API_KEY")
GAIA_MODEL_NAME = os.getenv("GAIA_MODEL_NAME")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

if not all([GAIA_NODE_URL, GAIA_API_KEY, GAIA_MODEL_NAME]):
    st.error("Please set GAIA_NODE_URL, GAIA_API_KEY, and GAIA_MODEL_NAME in your .env file.")
    st.stop()

# --- Initialize Services ---
llm = ChatOpenAI(
    model=GAIA_MODEL_NAME,
    api_key=GAIA_API_KEY,
    base_url=GAIA_NODE_URL,
    temperature=0.7,
)

redis_client = Redis.from_url(REDIS_URL, decode_responses=True)
try:
    redis_client.ping()
    st.sidebar.success("Connected to Gaia Node and Redis!")
except Exception as e:
    st.error(f"Failed to connect to Redis: {e}")
    st.stop()

# --- Caching Logic ---
CACHE_TTL_SECONDS = 3600 # Cache responses for 1 hour

def get_cache_key(messages):
    """Generate a unique cache key based on the conversation history."""
    # Convert messages to a JSON string for consistent hashing
    messages_str = json.dumps([{"role": m["role"], "content": m["content"]} for m in messages], sort_keys=True)
    # Create a hash of the message string
    return hashlib.sha256(messages_str.encode()).hexdigest()

def get_cached_response(cache_key):
    """Retrieve a response from Redis cache."""
    cached_json = redis_client.get(cache_key)
    if cached_json:
        try:
            cached_data = json.loads(cached_json)
            return cached_data.get("response_content"), cached_data.get("cached_at")
        except json.JSONDecodeError:
            return None, None
    return None, None

def cache_response(cache_key, response_content):
    """Store a response in Redis cache."""
    cache_data = {
        "response_content": response_content,
        "cached_at": datetime.now().isoformat()
    }
    redis_client.setex(cache_key, CACHE_TTL_SECONDS, json.dumps(cache_data))

# --- Streamlit App ---
st.title("🤖 Gaia Node with Redis Caching")
st.markdown("This app caches Gaia Node responses in Redis to avoid redundant API calls.")

# Cache stats in sidebar
num_cached_keys = redis_client.dbsize() # Note: This counts ALL keys, not just cache keys.
st.sidebar.metric("Approximate Total Keys in Redis", num_cached_keys)
if st.sidebar.button("Clear All Cache (ALL KEYS!)"):
    redis_client.flushdb()
    st.sidebar.success("Cache cleared!")

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Ask me anything! Responses are cached."}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask the Gaia Node (responses cached)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        cache_key = get_cache_key(st.session_state.messages)
        
        # Check cache first
        cached_response, cached_at = get_cached_response(cache_key)
        if cached_response:
            st.info(f"Retrieved from cache (saved at {cached_at})")
            st.markdown(cached_response)
            st.session_state.messages.append({"role": "assistant", "content": cached_response})
        else:
            with st.spinner("Thinking with Gaia (and caching the result)..."):
                try:
                    response = llm.invoke(st.session_state.messages)
                    response_content = response.content
                    
                    # Cache the new response
                    cache_response(cache_key, response_content)
                    st.success(f"Response generated and cached (TTL: {CACHE_TTL_SECONDS}s)")
                    
                    st.markdown(response_content)
                    st.session_state.messages.append({"role": "assistant", "content": response_content})
                except Exception as e:
                    st.error(f"Error calling Gaia Node: {e}")