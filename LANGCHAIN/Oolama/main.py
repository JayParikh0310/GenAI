import os
from dotenv import load_dotenv

from langchain_ollama import OllamaLLM
from langchain_ollama import OllamaEmbeddings

import streamlit as st

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain



load_dotenv()

## Langsmith Tracking
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]=os.getenv("LANGCHAIN_PROJECT")


loader=WebBaseLoader("https://docs.smith.langchain.com/tutorials/Administrators/manage_spend")
docs=loader.load()

text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
documents=text_splitter.split_documents(docs)

embeddings = OllamaEmbeddings(model="llama3")

vectorstoredb=FAISS.from_documents(documents,embeddings)

llm = OllamaLLM(model="llama3")

prompt=ChatPromptTemplate.from_template(
    """
    Answer the following question based only on the provided context:
    <context>
    {context}
    </context>

    Question: {input}
"""
)

document_chain=create_stuff_documents_chain(llm,prompt)
retriever=vectorstoredb.as_retriever()
retrieval_chain=create_retrieval_chain(retriever,document_chain)


st.title("Langchain Demo with Llama3")
input_text = st.text_input("What question do you have in mind?")

if input_text:
    response=retrieval_chain.invoke({"input":input_text})
    st.write(response['answer'])
