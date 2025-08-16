# app.py
import streamlit as st
from agno.agent import Agent
from agno.models.groq import Groq
from agno.tools.googlesearch import GoogleSearchTools
import pandas as pd
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# --- Define Agents for Mission Sustainability ---

# News Analyst
news_agent = Agent(
    name="News Analyst",
    role="Find recent sustainability news",
    model=Groq(id="qwen/qwen3-32b"),
    tools=[GoogleSearchTools()],
    instructions=[
        "Search for recent city-level sustainability initiatives from the past year.",
        "Return 3–4 unique examples with sources."
    ],
    show_tool_calls=True,
    markdown=True,
)

# Data Analyst
data_agent = Agent(
    name="Data Analyst",
    role="Analyze environmental datasets",
    model=Groq(id="qwen/qwen3-32b"),
    instructions=[
        "Given a CSV dataset (e.g. air quality), summarize key trends, averages, and anomalies.",
        "Explain the results clearly for city council members."
    ],
    show_tool_calls=False,
    markdown=True,
)

# Policy Reviewer
policy_agent = Agent(
    name="Policy Reviewer",
    role="Summarize government sustainability policies",
    model=Groq(id="qwen/qwen3-32b"),
    tools=[GoogleSearchTools()],
    instructions=[
        "Search government or official city sites for sustainability or climate policies.",
        "Summarize goals, targets, and major measures with references."
    ],
    show_tool_calls=True,
    markdown=True,
)

# Innovations Scout
innovations_agent = Agent(
    name="Innovations Scout",
    role="Scout innovative sustainability technologies",
    model=Groq(id="qwen/qwen3-32b"),
    tools=[GoogleSearchTools()],
    instructions=[
        "Search for recent innovations in urban sustainability technologies (e.g. smart grids, green buildings, waste-to-energy).",
        "Provide 2–3 promising examples with sources."
    ],
    show_tool_calls=True,
    markdown=True,
)

# --- Task Force Agent (team of all four) ---
taskforce_agent = Agent(
    team=[news_agent, data_agent, policy_agent, innovations_agent],
    model=Groq(id="qwen/qwen3-32b"),
    instructions=[
        "Combine the results from all agents into a single Sustainability Proposal.",
        "Structure output into: News, Data Insights, Policies, Innovations, and Final Recommendations."
    ],
    show_tool_calls=True,
    markdown=True,
)

# --- Streamlit UI ---
st.set_page_config(page_title="Mission Sustainability", page_icon="🌱")

st.title("🌱 Multi-Agent Task Force: Mission Sustainability")

st.write("""
**Learning Objectives**
1. Understand how to create multiple Agno agents with distinct roles.  
2. Learn to assign specific tasks to each agent.  
3. Collaborate agents into a team process.  
4. Experiment with Streamlit UI for running tasks interactively.  

**Scenario**  
Your student team has been hired by a Smart City Council to explore sustainable city ideas.  
You’ll build four agents that each perform a different task, then combine their results into one sustainability proposal.
""")

# Sidebar for agent selection
st.sidebar.header("Agent Selection")
agent_choice = st.sidebar.radio(
    "Choose which agent to use:",
    ("News Analyst", "Data Analyst", "Policy Reviewer", "Innovations Scout", "Full Task Force")
)

# Map choice to agent
if agent_choice == "News Analyst":
    selected_agent = news_agent
elif agent_choice == "Data Analyst":
    selected_agent = data_agent
elif agent_choice == "Policy Reviewer":
    selected_agent = policy_agent
elif agent_choice == "Innovations Scout":
    selected_agent = innovations_agent
else:
    selected_agent = taskforce_agent

# User input
user_query = st.text_area(
    "Enter your query or focus area:",
    placeholder="Example: Search for recent green projects in European cities"
)

# File upload (only needed for Data Analyst or Task Force)
uploaded_file = None
if agent_choice in ["Data Analyst", "Full Task Force"]:
    uploaded_file = st.file_uploader("Upload environmental dataset (CSV)", type=["csv"])

# Run analysis
if st.button("Run Task"):
    if agent_choice == "Data Analyst" and not uploaded_file:
        st.warning("Please upload a CSV file for the Data Analyst.")
    else:
        with st.spinner(f"Running {agent_choice}... please wait"):
            try:
                # Special case: Data Analyst with CSV
                if uploaded_file and agent_choice in ["Data Analyst", "Full Task Force"]:
                    df = pd.read_csv(uploaded_file)
                    st.write("📊 Dataset Preview:", df.head())
                    summary = df.describe(include="all").to_markdown()
                    prompt = f"Analyze this dataset:\n{summary}"
                    result = selected_agent.run(prompt)
                else:
                    result = selected_agent.run(user_query)

                if result and hasattr(result, "content"):
                    st.markdown(result.content)
                else:
                    st.warning("No content returned from the agent.")
            except Exception as e:
                st.error(f"Error: {e}")
