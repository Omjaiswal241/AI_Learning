from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from typing import Literal
from google import genai
from langsmith import wrappers
from pydantic import BaseModel
import json
from dotenv import load_dotenv

load_dotenv()

# ------------------ Schema ------------------

class DetectCallResponse(BaseModel):
    is_question_ai: bool

class CodingAIResponse(BaseModel):
    answer: str

# ------------------ Gemini Client ------------------

gemini_client = genai.Client()

client = wrappers.wrap_gemini(
    gemini_client,
    tracing_extra={
        "tags": ["gemini", "python"],
        "metadata": {
            "integration": "google-genai",
        },
    },
)

# ------------------ State ------------------

class State(TypedDict):
    user_message: str
    ai_message: str
    is_coding_question: bool

# ------------------ Nodes ------------------

def detect_query(state: State):

    SYSTEM_PROMPT = """
    You are an AI assistant. Your job is to detect if the user's query is related
    to coding question or not.

    Return ONLY JSON:
    {"is_question_ai": true} or {"is_question_ai": false}
    """

    user_message = state.get("user_message", "")

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=SYSTEM_PROMPT + "\nUser: " + user_message,
        config={
            "temperature": 0,
            "response_mime_type": "application/json"
        }
    )

    text = response.text.strip()

    is_coding = False

    try:
        result = json.loads(text)
        is_coding = result.get("is_question_ai", False)
    except:
        is_coding = text.lower() == "true"

    state["is_coding_question"] = is_coding
    return state


def route_edge(state: State) -> Literal["solve_coding_question", "solve_simple_question"]:
    is_coding_question = state.get("is_coding_question")

    if is_coding_question:
        return "solve_coding_question"
    else:
        return "solve_simple_question"


def solve_coding_question(state: State):

    SYSTEM_PROMPT = """
    You are an AI assistant. Your job is to resolve the user query based on coding problem.
    
    Return ONLY JSON:
    {"answer": "your answer"}
    """

    user_message = state.get("user_message", "")

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=SYSTEM_PROMPT + "\nUser: " + user_message,
        config={
            "temperature": 0,
            "response_mime_type": "application/json"
        }
    )

    text = response.text.strip()

    answer = ""

    try:
        result = json.loads(text)
        answer = result.get("answer", "")
    except:
        answer = text

    state["ai_message"] = answer
    return state


def solve_simple_question(state: State):

    SYSTEM_PROMPT = """
    You are an AI assistant. Your job is to chat with user.

    Return ONLY JSON:
    {"answer": "your answer"}
    """

    user_message = state.get("user_message", "")

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=SYSTEM_PROMPT + "\nUser: " + user_message,
        config={
            "temperature": 0,
            "response_mime_type": "application/json"
        }
    )

    text = response.text.strip()

    answer = ""

    try:
        result = json.loads(text)
        answer = result.get("answer", "")
    except:
        answer = text

    state["ai_message"] = answer
    return state


# ------------------ Graph ------------------

graph_builder = StateGraph(State)

graph_builder.add_node("detect_query", detect_query)
graph_builder.add_node("solve_coding_question", solve_coding_question)
graph_builder.add_node("solve_simple_question", solve_simple_question)
graph_builder.add_node("route_edge", route_edge)

graph_builder.add_edge(START, "detect_query")
graph_builder.add_conditional_edges("detect_query", route_edge)

graph_builder.add_edge("solve_coding_question", END)
graph_builder.add_edge("solve_simple_question", END)

graph = graph_builder.compile()

# ------------------ Run ------------------

def call_graph():
    state = {
        "user_message": "Write a Code for Longest Common Subsequence Problem in DSA",
        "ai_message": "",
        "is_coding_question": False
    }

    result = graph.invoke(state)

    print("Final Result", result)


call_graph()