import streamlit as st         ## Streamlit web app
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever  ###Retrival Chain and Retrival chain with history
from langchain_community.vectorstores import Chroma
from langchain_classic.chains.combine_documents import create_stuff_documents_chain      ###For document Chain

from langchain_community.chat_message_histories import ChatMessageHistory     ### Stores the chatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory         ###The Object type of chatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory   ###To get the new stuff and add it to ChatMessageHistory

from langchain_core.prompts import MessagesPlaceholder, ChatPromptTemplate    ###To pass previos message and to create a prompt
from langchain_groq import ChatGroq     ###Using Groq api
from langchain_huggingface import HuggingFaceEmbeddings    ###Hugging face embeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter    ###To split pdf texts
from langchain_community.document_loaders import PyMuPDFLoader     ###To load the PDF

import os      
from dotenv import load_dotenv     ###To get info from dotenv
load_dotenv()

os.environ['HF_TOKEN'] = os.getenv("HF_TOKEN")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

###The streamlit app
st.title("Conversational RAG with PDF uploads and chat history")
st.write("Upload the PDF's")

api_key = st.text_input("Enter your Groq API key:", type="password")   ### asking for api key
if api_key:
    llm = ChatGroq(groq_api_key = api_key, model="llama-3.3-70b-versatile")

    session_id = st.text_input("Session ID", value="default_session")   ###Chat interface

    if 'store' not in st.session_state:
        st.session_state.store={}

    uploaded_files = st.file_uploader("choose a pdf file",type="pdf",accept_multiple_files=True)

    if uploaded_files:
        documents = []

        for i, uploaded_file in enumerate(uploaded_files):
            tempPdf = f"./temp_{i}_{uploaded_file.name}"

            with open(tempPdf, "wb") as file:
                file.write(uploaded_file.getvalue())

            loader = PyMuPDFLoader(tempPdf)
            docs = loader.load()

            st.write(f"Loaded pages from {uploaded_file.name}:", len(docs))

            if docs:
                st.write("First page text preview:")
                st.write(docs[0].page_content[:500])

            documents.extend(docs)

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        splits = text_splitter.split_documents(documents)

        splits = [doc for doc in splits if doc.page_content.strip()]

        st.write("Total documents:", len(documents))
        st.write("Total valid splits:", len(splits))

        if not splits:
            st.error("PDF loaded, but no text chunks were created.")
            st.stop()

        vectorStore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings
        )

        retriever = vectorStore.as_retriever()

        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )

        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system",contextualize_q_system_prompt),
                MessagesPlaceholder("chathistory"),
                ("human", "{input}"),
            ]
        )

        history_aware_retriever = create_history_aware_retriever(llm, retriever,contextualize_q_prompt)


        ###Answer Question

        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the "
            "answer concise."
            "\n\n"
            "{context}"
        )

        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chathistory"),
                ("human", "{input}"),
            ]
        )

        question_answer_chain = create_stuff_documents_chain(llm,qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        def get_session_history(session: str) -> BaseChatMessageHistory:
            if session not in st.session_state.store:
                st.session_state.store[session] = ChatMessageHistory()
            return st.session_state.store[session]
        
        conversationalRagChain = RunnableWithMessageHistory(
            rag_chain, get_session_history,
            input_messages_key="input",
            history_messages_key="chathistory",
            output_messages_key="answer"
        )

        user_input = st.text_input("Your Question:")
        if user_input:
            session_history = get_session_history(session_id)
            response = conversationalRagChain.invoke(
                {"input": user_input},
                config={
                    "configurable":{"session_id":session_id}
                }
            )
            st.success(f"Assistant: {response['answer']}")
            st.write(st.session_state.store)
            st.write("Chat History: ", session_history.messages)

else:
    st.warning("Give the API key")


