from langchain_openai import ChatOpenAI
from fastapi import FastAPI
from pydantic import BaseModel
from tavily import TavilyClient
from langchain.tools import tool
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.chat_message_histories import ChatMessageHistory
import os
load_dotenv()
client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
app=FastAPI()
class ChatRequest(BaseModel):
    session_id:str
    message:str
    
@tool
def web_search(query: str):
    """Search the web."""
    
    response = client.search(
        query=query,
        max_results=1
    )
    if not response["results"]:
        return "No result found"
    return response["results"][0]["content"][:300]


tools = [
    web_search
]


llm=ChatOpenAI(
    model="openai/gpt-oss-20b:free",
    base_url="https://openrouter.ai/api/v1",
    temperature=0.2,
    api_key=os.getenv("OPENROUTER_API_KEY")
)

agent=create_agent(
    model=llm,
    tools=tools,
    system_prompt="""
You are a travel planning assistant.

Your job is to collect the following information:

1. Destination
2. Budget (in INR)
3. Number of days
4. Hotel preference (Budget, Standard, Luxury)

Rules:
- Ask ONLY one question at a time.
- Do not use web_search until all information has been collected.
- Remember previously provided answers.
- Once all information is collected, use web_search to find:
  - Weather information
  - Top attractions
  - Hotel recommendations matching the preference
- Then generate a travel plan.

The final travel plan should include:
- Weather summary
- Recommended hotel
- Top attractions
- Day-wise itinerary
- Estimated budget breakdown"""
)

store={}

def get_session_history(session_id:str):
    if session_id not in store:
        store[session_id]=ChatMessageHistory()
    return store[session_id]

@app.post("/chat")
def chat(request: ChatRequest):
    history=get_session_history(request.session_id)
    history.add_user_message(request.message)
    response = agent.invoke(
        {
            "messages":history.messages
        }
    )
    assistant_message=response["messages"][-1].content
    history.add_ai_message(assistant_message)
    return{
        "response":assistant_message
    }