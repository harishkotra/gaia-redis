import os
import logging
from datetime import datetime
from enum import Enum
from typing import List, Optional, Union, Dict

import streamlit as st
import ulid
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.checkpoint.redis import RedisSaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import MessagesState
from langgraph.prebuilt.chat_agent_executor import create_react_agent
from pydantic import BaseModel, Field
from redis import Redis
from redisvl.index import SearchIndex
from redisvl.query import CountQuery, VectorRangeQuery
from redisvl.query.filter import Tag
from redisvl.schema.schema import IndexSchema

# ---
# 1. PAGE CONFIGURATION (MUST BE THE FIRST STREAMLIT COMMAND)
# ---
st.set_page_config(page_title="Gaia Travel Agent", page_icon="✈️", layout="wide")


# ---
# 2. ENVIRONMENT AND CONFIGURATION SETUP
# ---
load_dotenv()

# Logger Setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Helper for Environment Variables
def get_env_variable(var_name: str) -> str:
    """Gets a required environment variable from .env or Streamlit secrets."""
    value = os.getenv(var_name)
    if value:
        return value
    try:
        if hasattr(st, 'secrets') and var_name in st.secrets:
            return st.secrets[var_name]
    except FileNotFoundError:
        pass
    st.error(
        f"Missing required configuration for '{var_name}'. "
        f"Please create a `.env` file in your project directory and add the variable."
    )
    st.code(f"{var_name}=\"your_value_here\"", language="shell")
    st.stop()

# Load Credentials
GAIA_NODE_URL = get_env_variable("GAIA_NODE_URL")
GAIA_MODEL_NAME = get_env_variable("GAIA_MODEL_NAME")
GAIA_API_KEY = get_env_variable("GAIA_API_KEY")
REDIS_URL = get_env_variable("REDIS_URL")


# ---
# 3. DATA MODELS (DEFINED EARLY AND GLOBALLY)
# ---
class MemoryType(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"

class Memory(BaseModel):
    content: str
    memory_type: MemoryType
    metadata: str

class StoredMemory(Memory):
    id: str
    memory_id: ulid.ULID = Field(default_factory=ulid.ULID)
    created_at: datetime = Field(default_factory=datetime.now)
    user_id: Optional[str] = None
    thread_id: Optional[str] = None
    memory_type: Optional[MemoryType] = None

# LangGraph state class, defined globally
class RuntimeState(MessagesState):
    pass


# ---
# 4. SERVICE CONNECTIONS AND WRAPPERS (LLM, EMBEDDINGS, REDIS)
# ---
@st.cache_resource
def get_redis_client() -> Redis:
    """Establishes and returns a Redis client connection."""
    try:
        client = Redis.from_url(REDIS_URL)
        client.ping()
        logger.info("Successfully connected to Redis.")
        return client
    except Exception as e:
        st.error(f"Failed to connect to Redis: {e}")
        st.stop()

redis_client = get_redis_client()

@st.cache_resource
def get_gaia_llm(_base_url, _api_key, _model_name) -> ChatOpenAI:
    """Initializes and returns the ChatOpenAI client for Gaia."""
    return ChatOpenAI(model=_model_name, api_key=_api_key, base_url=_base_url, temperature=0.7)

@st.cache_resource
def get_gaia_embeddings(_base_url, _api_key) -> OpenAIEmbeddings:
    """Initializes and returns the OpenAIEmbeddings client for Gaia."""
    return OpenAIEmbeddings(model="text-embedding-ada-002", api_key=_api_key, base_url=_base_url)

llm = get_gaia_llm(GAIA_NODE_URL, GAIA_API_KEY, GAIA_MODEL_NAME)
embeddings = get_gaia_embeddings(GAIA_NODE_URL, GAIA_API_KEY)

class GaiaEmbeddingsWrapper:
    """A wrapper to provide a consistent interface for the embedding client."""
    def __init__(self, _embedding_client: OpenAIEmbeddings):
        self._client = _embedding_client

    def embed(self, text: str) -> List[float]:
        return self._client.embed_query(text)

gaia_embed = GaiaEmbeddingsWrapper(embeddings)


# ---
# 5. REDISVL SEARCH INDEX SETUP
# ---
memory_schema = IndexSchema.from_dict({
    "index": {"name": "agent_memories", "prefix": "memory", "storage_type": "json"},
    "fields": [
        {"name": "content", "type": "text"},
        {"name": "memory_type", "type": "tag"},
        {"name": "user_id", "type": "tag"},
        {"name": "embedding", "type": "vector", "attrs": {
            "algorithm": "flat", "dims": 1536, "distance_metric": "cosine", "datatype": "float32"
        }},
    ],
})

@st.cache_resource
def setup_memory_index(_schema: IndexSchema, _redis_client: Redis) -> SearchIndex:
    """Creates (or overwrites) the search index in Redis."""
    index = SearchIndex(schema=_schema, redis_client=_redis_client)
    index.create(overwrite=True)
    logger.info("Long-term memory index is ready.")
    return index

long_term_memory_index = setup_memory_index(memory_schema, redis_client)


# ---
# 6. CORE MEMORY MANAGEMENT FUNCTIONS
# ---
SYSTEM_USER_ID = "system"

def similar_memory_exists(content: str, memory_type: MemoryType, user_id: str, distance_threshold: float = 0.1) -> bool:
    content_embedding = gaia_embed.embed(content)
    filters = (Tag("user_id") == user_id) & (Tag("memory_type") == memory_type)
    query = VectorRangeQuery(vector=content_embedding, vector_field_name="embedding", filter_expression=filters, distance_threshold=distance_threshold, num_results=1)
    return bool(long_term_memory_index.query(query))

def store_memory(content: str, memory_type: MemoryType, user_id: str, thread_id: str):
    if similar_memory_exists(content, memory_type, user_id):
        logger.info(f"Similar memory found for user {user_id}, skipping storage.")
        return
    embedding = gaia_embed.embed(content)
    memory_data = {
        "user_id": user_id, "content": content, "memory_type": memory_type.value,
        "created_at": datetime.now().isoformat(), "embedding": embedding,
        "memory_id": str(ulid.ULID()), "thread_id": thread_id,
    }
    long_term_memory_index.load([memory_data])
    logger.info(f"Stored {memory_type.value} memory for user {user_id}: {content}")

def retrieve_memories(query: str, user_id: str, memory_type: List[MemoryType], limit: int) -> List[StoredMemory]:
    vector_query = VectorRangeQuery(
        vector=gaia_embed.embed(query), vector_field_name="embedding",
        return_fields=["id", "content", "memory_type", "user_id"],
        num_results=limit, distance_threshold=0.3,
    )
    filter_str = f"@user_id:{{{user_id}}} @memory_type:{{{'|'.join(mt.value for mt in memory_type)}}}"
    vector_query.set_filter(filter_str)
    results = long_term_memory_index.query(vector_query)
    return [StoredMemory(**doc) for doc in results]


# ---
# 7. AGENT TOOLS
# ---
@tool
def save_user_preference(preference_key: str, preference_value: str, config: Optional[RunnableConfig] = None) -> str:
    """
    Use this tool to save a user's personal preference, constraint, allergy, interest,
    or any fact about them. This tool takes a `preference_key` (e.g., 'allergy', 
    'seating preference', 'interest') and a `preference_value` (e.g., 'shellfish', 
    'window seat', 'museums').
    """
    config = config or {}
    user_id = config.get("configurable", {}).get("user_id", SYSTEM_USER_ID)
    thread_id = config.get("configurable", {}).get("thread_id", "default_thread")
    
    # Combine the key and value into a human-readable sentence for better semantic search
    full_preference_statement = f"The user's {preference_key} is {preference_value}."
    
    try:
        # We always store these personal facts as EPISODIC memory.
        store_memory(full_preference_statement, MemoryType.EPISODIC, user_id, thread_id)
        return f"Successfully saved user preference: {full_preference_statement}"
    except Exception as e:
        return f"Error saving preference: {e}"

# The agent now only has one tool: to save memories. Retrieval is handled automatically.
tools = [save_user_preference]


# ---
# 8. LANGGRAPH WORKFLOW (ROBUST PROACTIVE MEMORY)
# ---
def retrieve_memories_node(state: RuntimeState, config: RunnableConfig) -> RuntimeState:
    """
    Node that proactively retrieves and injects long-term memories into the conversation.
    This runs BEFORE the main agent.
    """
    logger.info("Running proactive memory retrieval node...")
    user_message = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
    if not user_message:
        return state

    user_id = config["configurable"]["user_id"]
    
    # --- ENHANCED, RICHER QUERY ---
    # Create a query that is more likely to match general preferences.
    rich_query = (
        f"User profile, preferences, constraints, and allergies for user '{user_id}' "
        f"related to their current request about: {user_message.content}"
    )

    retrieved_memories = retrieve_memories(
        query=rich_query,  # Use the new rich query
        user_id=user_id,
        memory_type=[MemoryType.EPISODIC, MemoryType.SEMANTIC],
        limit=5
    )

    if retrieved_memories:
        memory_str = "Relevant long-term memories about this user:\n" + "\n".join(
            f"- {mem.content}" for mem in retrieved_memories
        )
        memory_message = SystemMessage(content=memory_str)
        state["messages"].insert(0, memory_message)
        logger.info(f"Injected {len(retrieved_memories)} memories into the context for user {user_id}.")
        
    return state

@st.cache_resource
def get_compiled_graph():
    """Defines and compiles the LangGraph agent workflow."""
    redis_saver = RedisSaver(redis_client=redis_client)
    redis_saver.setup()

    # --- FINAL, DEFINITIVE SYSTEM PROMPT ---
    system_prompt = SystemMessage(
        content="""You are a helpful travel assistant.
        
        **Your Core Responsibilities:**
        1.  **Use Your Memory:** At the start of our conversation, I will provide relevant long-term memories. You MUST use this information to personalize your response and follow all user preferences and constraints (like allergies or budget).
        2.  **Save New Memories:** When the user states a personal preference, a fact about themselves, a constraint (like an allergy), an interest, or a past experience, **you MUST use the `save_user_preference` tool.**
        
        **Tool Usage Example:**
        If a user says 'I am allergic to nuts', you MUST call the tool like this:
        `save_user_preference(preference_key='allergy', preference_value='nuts')`
        
        Your primary job is to be helpful, personal, and context-aware."""
    )
    
    agent_llm = get_gaia_llm(GAIA_NODE_URL, GAIA_API_KEY, GAIA_MODEL_NAME).bind_tools(tools)
    travel_agent = create_react_agent(model=agent_llm, tools=tools, checkpointer=redis_saver, prompt=system_prompt)

    # --- The rest of the function is unchanged ---
    def respond_to_user(state: RuntimeState, config: RunnableConfig) -> RuntimeState:
        result = travel_agent.invoke({"messages": state["messages"]}, config=config)
        state["messages"].append(result["messages"][-1])
        return state

    def summarize_conversation(state: RuntimeState, config: RunnableConfig) -> RuntimeState:
        if len(state["messages"]) < 6: return state
        summarizer_llm = get_gaia_llm(GAIA_NODE_URL, GAIA_API_KEY, GAIA_MODEL_NAME)
        history = "\n".join([f"{msg.type}: {msg.content}" for msg in state["messages"]])
        prompt = f"Create a concise summary of this conversation, including key preferences and decisions:\n\n{history}"
        summary_response = summarizer_llm.invoke([SystemMessage(content=prompt)])
        summary_message = SystemMessage(content=f"Summary of prior conversation: {summary_response.content}")
        state["messages"] = [summary_message, state["messages"][-1]]
        return state

    workflow = StateGraph(RuntimeState)
    workflow.add_node("retrieve_memories", retrieve_memories_node)
    workflow.add_node("agent", respond_to_user)
    workflow.add_node("summarize", summarize_conversation)
    workflow.set_entry_point("retrieve_memories")
    workflow.add_edge("retrieve_memories", "agent")
    workflow.add_edge("agent", "summarize")
    workflow.add_edge("summarize", END)
    return workflow.compile(checkpointer=redis_saver)

graph = get_compiled_graph()


# ---
# 9. UTILITY FUNCTION FOR STATS
# ---
@st.cache_data(ttl=10)
def get_redis_stats():
    """Fetches key statistics from Redis."""
    info = redis_client.info()
    try:
        memory_count = long_term_memory_index.query(CountQuery())
    except Exception:
        memory_count = "N/A"
    return {
        "memory_usage": info.get("used_memory_human", "N/A"),
        "total_keys": info.get("db0", {}).get("keys", "N/A"),
        "long_term_memories": memory_count,
    }


# ---
# 10. STREAMLIT USER INTERFACE
# ---
st.title("✈️ Memory-Enabled Travel Agent")
st.markdown("This agent remembers your preferences across conversations. Powered by a **Gaia Node** and **Redis**.")

# Sidebar for user and thread management
with st.sidebar:
    st.header("⚙️ User & Conversation")
    user_id = st.text_input("Your User ID", value="demo_user")
    if "user_id" not in st.session_state or st.session_state.user_id != user_id:
        st.session_state.user_id = user_id
        st.session_state.threads = {"Default Conversation": f"thread_{str(ulid.ULID())}"}
        st.session_state.current_thread_name = "Default Conversation"
        st.session_state.messages = []

    if st.button("➕ New Conversation"):
        new_thread_name = f"Conversation #{len(st.session_state.threads) + 1}"
        st.session_state.threads[new_thread_name] = f"thread_{str(ulid.ULID())}"
        st.session_state.current_thread_name = new_thread_name
        st.session_state.messages = []
        st.rerun()

    thread_name = st.selectbox(
        "Choose a conversation",
        options=list(st.session_state.threads.keys()),
        key="current_thread_name"
    )
    thread_id = st.session_state.threads[thread_name]

    with st.expander("📊 Redis Usage Stats", expanded=True):
        stats = get_redis_stats()
        st.metric("Memory Usage", stats["memory_usage"])
        st.metric("Total Keys in DB", stats["total_keys"])
        st.metric("Long-Term Memories", stats["long_term_memories"])

# Main Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask me about your travel plans..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            conversation_history = [
                HumanMessage(content=msg["content"]) if msg["role"] == "user"
                else AIMessage(content=msg["content"])
                for msg in st.session_state.messages
            ]
            state = RuntimeState(messages=conversation_history)
            config = RunnableConfig(configurable={"thread_id": thread_id, "user_id": user_id})

            try:
                final_state = None
                for result in graph.stream(state, config=config, stream_mode="values"):
                    final_state = RuntimeState(**result)
                if final_state:
                    ai_messages = [m for m in final_state["messages"] if isinstance(m, AIMessage)]
                    response_content = ai_messages[-1].content if ai_messages else "Sorry, I couldn't generate a response."
                else:
                    response_content = "An error occurred while processing your request."
                st.markdown(response_content)
                st.session_state.messages.append({"role": "assistant", "content": response_content})
            except Exception as e:
                logger.exception(f"Error during agent invocation: {e}")
                st.error("I'm sorry, I encountered an error. Please try again.")