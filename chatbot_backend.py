import os
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, AnyMessage, BaseMessage
from typing import TypedDict, Annotated, Literal
import operator
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
import sqlite3


load_dotenv()
os.environ['GROQ_API_KEY']=os.getenv('GROQ_API_KEY')


class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage],add_messages]


# llm=ChatGroq(model='llama-3.3-70b-versatile')
# llm=ChatGroq(model='llama-3.1-8b-instant')
llm=ChatGoogleGenerativeAI(model='gemini-2.5-pro',google_api_key="AIzaSyDhxvcbec4zyGRfXLYGUBfoyHL7kYhd3JI")

def chat_node(state : ChatState):
    res=llm.invoke(state['messages'])
    return {'messages': [res]}

# Creating database
conn=sqlite3.connect(database='chatbot.db', check_same_thread=False)


cp=SqliteSaver(conn=conn)
graph=StateGraph(ChatState)
graph.add_node('chat_node',chat_node)

graph.add_edge(START,'chat_node')
graph.add_edge('chat_node',END)

chatbot=graph.compile(checkpointer=cp)

def retrieve_all_threads():
    all_threads=set()
    for c in cp.list(None):
        all_threads.add(str(c.config['configurable']['thread_id']))

    return list(all_threads)

# print(chatbot.invoke('What is the maximum allowable bearing temperature threshold for centrifugal pumps in the Ethylene Unit?',config= {"configurable": {"thread_id": "12"}}))