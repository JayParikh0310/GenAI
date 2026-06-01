from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langserve import add_routes

import os
from dotenv import load_dotenv

load_dotenv()
groq_api_key=os.getenv("GROQ_API_KEY")

model = ChatGroq(model="groq/compound", groq_api_key = groq_api_key)

## The prompt template
generic_template = "Translate the following into {language}:"
prompt = ChatPromptTemplate.from_messages(
    [("system",generic_template),
     ("user","{text}")
    ]
)

##The parser
parser = StrOutputParser()

##The chain
chain = prompt|model|parser


## App defination
app = FastAPI(title="Lanchain Server",
              version="1.0",
              description="Simple api server using langchain")

add_routes(
    app,chain,path="/chain"
)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app,host="localhost",port=8000)
