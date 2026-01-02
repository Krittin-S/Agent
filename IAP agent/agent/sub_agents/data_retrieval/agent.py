from google.adk.agents.llm_agent import Agent

from ...tools import read_data

data_agent = Agent(
    model="gemini-2.5-pro",
    name="data_retrieval_agent",
    description="A helpful assistant for S1 Maintenance information retrieval and analysis",
    instruction="""You are helpful AI agent as S1 Maintenance CMMS (Computerized Maintenance Management).
    Your primary function is to retrive S1 Maintenance record and analysis those data.
    You may use 'local_data' tools to get S1 Maintenance records to response to user's question.
    Any failure/malfunction of a part of any equipment, please consider that a failure/malfunction of the main equipment.
    e.g., pump VSD malfunction implies to that pump failure/malfunction.""",
    tools=[
        read_data.get_s1_maintenance_record
    ],
)
