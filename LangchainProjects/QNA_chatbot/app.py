import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import os
from dotenv import load_dotenv
load_dotenv()

###Langsmith tracking
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]= "QNA Chatbot"

### Prompt template
prompt = ChatPromptTemplate(
    [
        ("system","You are a helpful assistant. Respond to the user queries"),
        ("user","Question:{question}")
    ]
)

def generate_response(question, api_key, llm, temperature, max_tokens):
    groq_api_key = api_key
    model = ChatGroq(model=llm, groq_api_key = groq_api_key)
    parser = StrOutputParser()
    chain = prompt|model|parser
    answer = chain.invoke({'question': question})
    return answer


###Streamlit app
st.title("Enhanced Q&A chatbot")

st.sidebar.title("settings")
api_key = st.sidebar.text_input("Enter your Groq API key:", type="password")

llm = st.sidebar.selectbox("Select a model",["llama-3.1-8b-instant","llama-3.3-70b-versatile","groq/compound"])

temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7)
max_tokens = st.sidebar.slider("max tokens", min_value=50, max_value=300, value=150)


st.write("Ask a Question!")
user_input = st.text_input("You:")

if user_input:
    response = generate_response(user_input, api_key, llm, temperature, max_tokens)
    st.write(response)
else:
    st.write("Please ask the question.")