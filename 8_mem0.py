from mem0 import Memory
import google.generativeai as genai
from dotenv import load_dotenv
import os
import time

load_dotenv()

# ---------- Helper: Require ENV ----------
def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Environment variable '{name}' is not set.")
    return value


# ---------- Mem0 Config ----------
config = {
    "version": "v1.1",
    "embedder": {
        "provider": "gemini",
        "config": {"api_key": require_env("GEMINI_API_KEY")},
    },
    "llm": {
        "provider": "gemini",
        "config": {
            "model": "gemini-2.5-flash",   # cheaper model
            "temperature": 0.2,
            "max_tokens": 500,
        }
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": "localhost",
            "port": 6333,
            "embedding_model_dims": 768,
        }
    },
    "graph_store": {
        "provider": "neo4j",
        "config": {
            "url": require_env("NEO4J_URL"),
            "username": require_env("NEO4J_USERNAME"),
            "password": require_env("NEO4J_PASSWORD"),
        }
    }
}

# ---------- Initialize ----------
mem_client = Memory.from_config(config)

genai.configure(api_key=require_env("GEMINI_API_KEY"))
gemini_client = genai.GenerativeModel("gemini-2.5-flash")


# ---------- Helper: Safe Gemini Call ----------
def safe_generate(prompt):
    while True:
        try:
            response = gemini_client.generate_content(prompt)
            return response.text
        except Exception as e:
            print("Rate limit hit. Waiting 40 seconds...")
            time.sleep(40)


# ---------- Helper: Format Memories ----------
def format_memories(memories):
    if not memories:
        return "No past memories found."
    
    if isinstance(memories, list) and len(memories) > 0:
        if isinstance(memories[0], dict):
            return "\n".join([m.get("memory", str(m)) for m in memories])
        else:
            return "\n".join([str(m) for m in memories])
    
    if isinstance(memories, str):
        return memories
    
    return str(memories)


# ---------- Chat Function ----------
def chat(message, user_id="om"):
    
    # 1. Retrieve memories
    memories = mem_client.search(message, user_id=user_id, limit=5)
    memory_text = format_memories(memories)
    
    print("\n[MEMORIES]")
    print(memory_text)
    
    # 2. Prompt
    prompt = f"""
    You are a personal AI assistant with long-term memory.

    Use past memories if relevant.

    Past memories:
    {memory_text}

    User message:
    {message}
    """
    
    # 3. Generate response
    reply = safe_generate(prompt)
    
    # 4. Store conversation
    mem_client.add(
        f"User: {message} | Assistant: {reply}",
        user_id=user_id
    )
    
    return reply


# ---------- CLI Loop ----------
while True:
    message = input(">> ")
    
    if message.lower() in ["exit", "quit", "bye"]:
        print("BOT: Goodbye!")
        break
    
    print("BOT:", chat(message))