import os

import yaml
from crewai import Agent, Task, Crew, Process, LLM

# Set up local LLM via LM Studio's API (replace port if changed)
os.environ["OPENAI_API_KEY"] = "lm-studio"  # Dummy key; local server doesn't need one
os.environ["OPENAI_API_BASE"] = "http://localhost:1234/v1"  # Your LM Studio server URL
os.environ["OPENAI_MODEL_NAME"] = "qwen/qwen3-vl-4b"  # Model name as loaded in LM Studio

# Load YAML configs
with open('config/agents.yaml', 'r') as f:
    agents_config = yaml.safe_load(f)

with open('config/tasks.yaml', 'r') as f:
    tasks_config = yaml.safe_load(f)

# Define LLM instance (shared for all agents)
local_llm = LLM(
    model="openai/qwen/qwen3-vl-4b",  # Prefix with 'openai/' for custom endpoints
    base_url="http://localhost:1234/v1",
    api_key="lm-studio",
    temperature=0.7
)

# Create agents from YAML (example; expand for all roles)
product_owner = Agent(
    role=agents_config['agents'][0]['role'],  # 'ProductOwner'
    goal="Collect and refine client requirements",  # Derive from your YAML 'description'
    backstory="Bridge between client and team",  # From 'description'
    llm=local_llm,  # Use local model
    verbose=True  # For debugging
)

tech_lead = Agent(
    role=agents_config['agents'][1]['role'],  # 'TechLead'
    goal="Design architecture and guide team",
    backstory="Seasoned Java expert",
    llm=local_llm,
    verbose=True
)
#
# # For multiples (e.g., Developers): Create a list
# developers = []
# for i in range(1):  # From your 'instances: 3'
#     developers.append(Agent(
#         role=f"Developer{i+1}",
#         goal="Implement Java features",
#         backstory="Experienced developer",
#         llm=local_llm,
#         verbose=True,
#         allow_delegation=True  # Allows collaboration
#     ))
developer = Agent(
    role=agents_config['agents'][2]['role'],
    goal="Implement Java features",
    backstory="Experienced developer",
    llm=local_llm,
    verbose=True,
    allow_delegation=True  # Allows collaboration
)
# qa_testers = []
# for i in range(1):  # From your 'instances: 3'
#     qa_testers.append(Agent(
#         role=f"QATester{i+1}",
#         goal="Implement Java features",
#         backstory="Experienced developer",
#         llm=local_llm,
#         verbose=True,
#         allow_delegation=True  # Allows collaboration
#     ))

qa_tester = Agent(
    role=agents_config['agents'][3]['role'],
    goal="Test the Java features implemented by the developers",
    backstory="Quality Assurance specialist",
    llm=local_llm,
    verbose=True,
    allow_delegation=True  # Allows collaboration
)

# dev_ops = Agent(
#     role=agents_config['agents'][1]['role'],  # 'TechLead'
#     goal="Design architecture and guide team",
#     backstory="Seasoned Java expert",
#     llm=local_llm,
#     verbose=True
# )
#
# security_agent = Agent(
#     role=agents_config['agents'][1]['role'],  # 'TechLead'
#     goal="Design architecture and guide team",
#     backstory="Seasoned Java expert",
#     llm=local_llm,
#     verbose=True
# )
# # Similarly define qa_testers (2), devops, security_agent
#
# # Define tasks from YAML (example; map to your tasks.yaml)
gather_requirements = Task(
    description=tasks_config['tasks']['gather_requirements']['description'],
    expected_output=tasks_config['tasks']['gather_requirements']['expected_output'],
    agent=product_owner
)

design_architecture = Task(
    description=tasks_config['tasks']['design_architecture']['description'],
    expected_output=tasks_config['tasks']['design_architecture']['expected_output'],
    agent=tech_lead
)

assign_tasks = Task(
    description=tasks_config['tasks']['assign_tasks']['description'],
    expected_output=tasks_config['tasks']['assign_tasks']['expected_output'],
    agent=tech_lead
)

implement_feature = Task(
    description=tasks_config['tasks']['implement_feature']['description'],
    expected_output=tasks_config['tasks']['implement_feature']['expected_output'],
    agent=developer
)

code_review = Task(
    description=tasks_config['tasks']['code_review']['description'],
    expected_output=tasks_config['tasks']['code_review']['expected_output'],
    agent=tech_lead
)

perform_testing = Task(
    description=tasks_config['tasks']['perform_testing']['description'],
    expected_output=tasks_config['tasks']['perform_testing']['expected_output'],
    agent=qa_tester
)
# design_architecture = Task(
#     description=tasks_config['tasks']['design_architecture']['description'],
#     expected_output=tasks_config['tasks']['design_architecture']['expected_output'],
#     agent=tech_lead
# )

# Add more tasks...

# Assemble the crew
# agents = [product_owner, tech_lead, developers, qa_testers, ]  # Add all
agents = [product_owner, tech_lead, developer, qa_tester]  # Add all
tasks = [gather_requirements, design_architecture, assign_tasks, implement_feature, code_review,
         perform_testing]  # Sequence from workflows
# tasks = [gather_requirements, design_architecture, ...]  # Sequence from workflows

development_crew = Crew(
    agents=agents,
    tasks=tasks,
    process=Process.hierarchical,  # TechLead delegates to others
    verbose=True,  # Detailed logs
    manager_llm=local_llm  # For hierarchical decisions
)

# Run example (call this in main.py or directly)
result = development_crew.kickoff(inputs={"client_request": "Build a Java REST API for user management"})
print(result)
