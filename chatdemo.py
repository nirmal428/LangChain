from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage , HumanMessage, AIMessage
import streamlit as st
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
    task="text-generation",
)

model = ChatHuggingFace(llm=llm)

chat_history = [
    SystemMessage(content="you are a helpful AI")
]


while True:
    user_input = input("You : ")
    chat_history.append(HumanMessage(content=user_input))
    if user_input == 'exit':
        break
    result= model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print("AI : ",result.content)

print(chat_history)    

