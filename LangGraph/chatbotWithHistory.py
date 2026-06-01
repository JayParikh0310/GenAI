from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver

from typing import TypedDict, Annotated, Literal
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun

import streamlit as st
import requests
import os
import uuid
from dotenv import load_dotenv


# -----------------------------
# ENV + LLM
# -----------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model="llama-3.3-70b-versatile",
    temperature=0
)


# -----------------------------
# TOOLS
# -----------------------------

ddg = DuckDuckGoSearchRun()

@tool
def internet_search(query: str) -> str:
    """Search the internet for current or general information."""
    try:
        return ddg.invoke(query)
    except Exception as e:
        return f"Internet search error: {e}"


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic mathematical expression like '2 + 3 * 4'."""

    question = expression

    prompt = f"""
        You are an expression extractor.

        Your task is to extract only the mathematical expression from the user's question.

        User question:
        {question}

        Rules:
        - Return only the expression.
        - Do not solve it.
        - Do not explain anything.
        - Do not include words.
        - Use only numbers and operators: + - * / % ( )
        - If the user says "plus", convert it to +.
        - If the user says "minus", convert it to -.
        - If the user says "times", "multiplied by", or "into", convert it to *.
        - If the user says "divided by", convert it to /.

        Examples:
        "What is 3+5-2?" -> 3+5-2
        "calculate 10 divided by 2 plus 7" -> 10/2+7
        "what is (5 + 3) times 2" -> (5+3)*2

        Return only the final expression.
        """

    response = llm.invoke(prompt)
    expression_only = response.content.strip()


    try:
        allowed_chars = "0123456789+-*/(). %"
        if not all(char in allowed_chars for char in expression_only):
            return "Invalid expression. Use only numbers and basic operators."

        result = eval(expression_only)
        return str(result)

    except Exception as e:
        return f"Calculator error: {e}"


@tool
def get_stock_price(symbol: str) -> str:
    """Fetch the latest stock price for a ticker symbol like AAPL, TSLA, MSFT, NVDA."""
    try:
        if not ALPHA_VANTAGE_API_KEY:
            return "Missing ALPHA_VANTAGE_API_KEY in .env file."

        symbol = symbol.upper().strip()

        url = (
            "https://www.alphavantage.co/query"
            f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey={ALPHA_VANTAGE_API_KEY}"
        )

        response = requests.get(url, timeout=10)
        data = response.json()

        quote = data.get("Global Quote", {})
        price = quote.get("05. price")

        if not price:
            return f"No stock price found for {symbol}. Raw response: {data}"

        return f"The latest available price for {symbol} is {price}."

    except Exception as e:
        return f"Stock price tool error: {e}"


# -----------------------------
# STATE
# -----------------------------

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -----------------------------
# ROUTER
# -----------------------------

class ToolRoute(BaseModel):
    route: Literal["internet_search", "calculator", "stock_price", "normal_chat"] = Field(
        ...,
        description="Choose the best route for the user's question."
    )


router_llm = llm.with_structured_output(ToolRoute)

route_prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a router for a chatbot.

Choose exactly one route:

- calculator: Use this only when the user asks for a mathematical calculation.
- stock_price: Use this only when the user asks for a stock/share price or ticker price.
- internet_search: Use this for current, recent, factual, general knowledge, people, places, news, or web information.
- normal_chat: Use this for normal conversation, explanations, coding help, or anything that does not need a tool.

Return only the structured route.
"""),
    ("human", "{question}")
])

tool_router = route_prompt | router_llm


def route_question(state: ChatState):
    question = state["messages"][-1].content

    result = tool_router.invoke({
        "question": question
    })

    print("ROUTE:", result.route)

    return result.route


# -----------------------------
# GRAPH NODES
# -----------------------------

def internet_search_node(state: ChatState):
    print("---INTERNET SEARCH NODE---")

    question = state["messages"][-1].content
    result = internet_search.invoke(question)

    tool_message = AIMessage(
        content=f"Internet search result:\n{result}"
    )

    return {
        "messages": [tool_message]
    }


def calculator_node(state: ChatState):
    print("---CALCULATOR NODE---")

    question = state["messages"][-1].content
    result = calculator.invoke(question)

    tool_message = AIMessage(
        content=f"Calculation result:\n{result}"
    )

    return {
        "messages": [tool_message]
    }


def stock_price_node(state: ChatState):
    print("---STOCK PRICE NODE---")

    question = state["messages"][-1].content

    # Let LLM extract ticker symbol simply
    ticker_prompt = f"""
Extract only the stock ticker symbol from the user's question.
Return only the ticker symbol, nothing else.

Question:
{question}

Examples:
"What is Apple stock price?" -> AAPL
"Tesla share price" -> TSLA
"price of Microsoft stock" -> MSFT
"""

    ticker_response = llm.invoke(ticker_prompt)
    ticker = ticker_response.content.strip()

    result = get_stock_price.invoke(ticker)

    tool_message = AIMessage(
        content=f"Stock price result for {ticker}:\n{result}"
    )

    return {
        "messages": [tool_message]
    }


def normal_chat_node(state: ChatState):
    print("---NORMAL CHAT NODE---")

    messages = [
        SystemMessage(content="""
You are a helpful assistant.
Answer clearly and simply.
""")
    ] + state["messages"]

    response = llm.invoke(messages)

    return {
        "messages": [response]
    }


def final_answer_node(state: ChatState):
    print("---FINAL ANSWER NODE---")

    messages = state["messages"]

    # Get latest user question
    latest_question = None
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            latest_question = msg.content
            break

    # Get latest tool result
    latest_tool_result = None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and (
            msg.content.startswith("Internet search result:")
            or msg.content.startswith("Calculation result:")
            or msg.content.startswith("Stock price result")
        ):
            latest_tool_result = msg.content
            break

    if not latest_question:
        latest_question = "No user question found."

    if not latest_tool_result:
        latest_tool_result = "No tool result found."

    prompt = f"""
You are a helpful assistant.

Answer the user's question using the tool result below.

User question:
{latest_question}

Tool result:
{latest_tool_result}

Instructions:
- Give a clear final answer.
- Do not just repeat raw tool output.
- If the tool result is enough, answer confidently.
- If the tool result is not enough, say what is missing.
"""

    response = llm.invoke([
        SystemMessage(content="You write clear final answers from tool results."),
        HumanMessage(content=prompt)
    ])

    # Fallback if LLM gives empty response
    if not response.content.strip():
        response = AIMessage(
            content=f"I found this relevant information:\n\n{latest_tool_result}"
        )

    return {
        "messages": [response]
    }



# Checkpointer
if "checkpointer" not in st.session_state:
    st.session_state["checkpointer"] = InMemorySaver()


# Build graph only once
if "chatbot" not in st.session_state:
    graph = StateGraph(ChatState)

    graph.add_node("internet_search", internet_search_node)
    graph.add_node("calculator", calculator_node)
    graph.add_node("stock_price", stock_price_node)
    graph.add_node("normal_chat", normal_chat_node)
    graph.add_node("final_answer", final_answer_node)

    graph.add_conditional_edges(
        START,
        route_question,
        {
            "internet_search": "internet_search",
            "calculator": "calculator",
            "stock_price": "stock_price",
            "normal_chat": "normal_chat",
        }
    )

    graph.add_edge("internet_search", "final_answer")
    graph.add_edge("calculator", "final_answer")
    graph.add_edge("stock_price", "final_answer")
    graph.add_edge("normal_chat", END)
    graph.add_edge("final_answer", END)

    st.session_state["chatbot"] = graph.compile(
        checkpointer=st.session_state["checkpointer"]
    )


chatbot = st.session_state["chatbot"]

# -----------------------------
# STREAMLIT APP
# -----------------------------

def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

def load_convo(thread_id):
    state =  chatbot.get_state(config = {"configurable": {"thread_id": thread_id}})
    if not state.values:
        return []
    if "messages" not in state.values:
        return []
    
    return state.values['messages']

def thread_has_messages(thread_id):
    messages = load_convo(thread_id)
    return len(messages) > 0

def remove_empty_threads():
    st.session_state["chat_threads"] = [
        thread_id
        for thread_id in st.session_state["chat_threads"]
        if thread_has_messages(thread_id) or st.session_state["thread_id"] == thread_id
    ]


st.title("LangGraph Chatbot with Manual Tool Routing")


# Thread ID
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid.uuid4())

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "chat_threads" not in st.session_state:
    st.session_state['chat_threads'] = []

add_thread(st.session_state["thread_id"])

remove_empty_threads()


CONFIG = {
    "configurable": {
        "thread_id": st.session_state["thread_id"]
    }
}


# Sidebar
if st.sidebar.button("New Chat"):
    st.session_state["message_history"] = []
    st.session_state["thread_id"] = str(uuid.uuid4())
    add_thread(st.session_state["thread_id"])


st.sidebar.title("My Conversations")
for thread_id in st.session_state["chat_threads"]:
    if st.sidebar.button(thread_id):
        st.session_state["thread_id"] = thread_id

        messages = load_convo(thread_id)
        print(messages)

        temp_messages = []

        for msg in messages:
            if isinstance(msg, HumanMessage):
                role="user"
            else:
                role = "assistant"
            temp_messages.append({'role':role, 'content':msg.content})

        st.session_state["message_history"] = temp_messages
        st.rerun()
        


# Display old messages
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_input = st.chat_input("Type here")


if user_input:

    st.session_state["message_history"].append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    ai_message = ""

    with st.chat_message("assistant"):
        response_placeholder = st.empty()

        with st.status("Thinking...", expanded=True) as status:

            for event in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="updates"
            ):

                if "internet_search" in event:
                    st.write("🔎 Internet search used")
                    tool_msg = event["internet_search"]["messages"][-1]

                    with st.expander("View internet search result"):
                        st.write(tool_msg.content)

                elif "calculator" in event:
                    st.write("🧮 Calculator used")
                    tool_msg = event["calculator"]["messages"][-1]

                    with st.expander("View calculation result"):
                        st.write(tool_msg.content)

                elif "stock_price" in event:
                    st.write("📈 Stock price tool used")
                    tool_msg = event["stock_price"]["messages"][-1]

                    with st.expander("View stock result"):
                        st.write(tool_msg.content)

                elif "normal_chat" in event:
                    st.write("💬 Normal chat response")

                    messages = event["normal_chat"].get("messages", [])
                    if messages:
                        ai_message = messages[-1].content
                        response_placeholder.markdown(ai_message)

                elif "final_answer" in event:
                    st.write("✅ Final answer generated")

                    messages = event["final_answer"].get("messages", [])
                    if messages:
                        ai_message = messages[-1].content
                        response_placeholder.markdown(ai_message)

            status.update(
                label="Done",
                state="complete",
                expanded=False
            )

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )