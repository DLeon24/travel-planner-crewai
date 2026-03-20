# ============================================================================
# MULTI-AGENT TRAVEL PLANNING SYSTEM
# ============================================================================
# This file defines the Crew (team) of agents working together
# to create personalized travel itineraries.
#
# Architecture: 5 specialized agents + 5 sequential tasks
# ============================================================================

import os

# Import core CrewAI components
from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task  # Code organization decorators
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI  # LLM (language model)

from .tools.custom_tool import InternetSearchTool  # Our search tool


# @CrewBase DECORATOR: Indicates this class defines a Crew
@CrewBase
class TravelCrew:
    """TravelCrew for planning personalized trips."""

    # YAML files with agent and task configurations
    # This separates code logic from role/goal definitions
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    # CONSTRUCTOR: Runs when creating a Crew instance
    def __init__(self) -> None:
        load_dotenv()  # Load environment variables (.env)

        # Initialize the search tool used by agents
        self.search_tool = InternetSearchTool()

        # Configure the LLM used by all agents
        self.llm = ChatOpenAI(model=os.getenv("MODEL"))

    # ========================================================================
    # AGENT DEFINITIONS
    # ========================================================================
    # Each method with @agent defines a specialized worker
    # The @agent decorator auto-registers the agent in self.agents
    # ========================================================================

    @agent
    def cultural_expert_agent(self) -> Agent:
        """Finds tourist attractions, museums, and historical sites."""
        return Agent(
            config=self.agents_config[
                "cultural_expert_agent"
            ],  # Reads role, goal, backstory from YAML
            tools=[self.search_tool],  # CAN SEARCH THE INTERNET!
            verbose=True,  # Shows agent reasoning in console
        )

    @agent
    def local_gourmet_agent(self) -> Agent:
        """Finds restaurants, local food, and dining experiences."""
        return Agent(
            config=self.agents_config["local_gourmet_agent"],
            tools=[self.search_tool],  # CAN SEARCH THE INTERNET!
            verbose=True,
        )

    @agent
    def logistics_agent(self) -> Agent:
        """Finds flights, hotels, transport, and budget optimization."""
        return Agent(
            config=self.agents_config["logistics_agent"],
            tools=[self.search_tool],  # CAN SEARCH THE INTERNET!
            verbose=True,
        )

    @agent
    def itinerary_planner_agent(self) -> Agent:
        """Organizes all information into a day-by-day itinerary."""
        return Agent(
            config=self.agents_config["itinerary_planner_agent"],
            verbose=True,
            # No tools: only organizes information from other agents
        )

    @agent
    def travel_writer_agent(self) -> Agent:
        """Writes the final itinerary in Markdown format."""
        return Agent(
            config=self.agents_config["travel_writer_agent"],
            verbose=True,
            # No tools: only writes the final document
        )

    # ========================================================================

    # ========================================================================
    # TASK DEFINITIONS
    # ========================================================================
    # Each method with @task defines a specific job for an agent
    # The @task decorator auto-registers the task in self.tasks
    # ========================================================================

    @task
    def cultural_task(self) -> Task:
        """Task: Research destination cultural attractions."""
        return Task(
            config=self.tasks_config[
                "cultural_task"
            ],  # Reads description and expected_output from YAML
        )

    @task
    def gastronomy_task(self) -> Task:
        """Task: Research restaurants and dining experiences."""
        return Task(
            config=self.tasks_config["gastronomy_task"],
        )

    @task
    def logistics_task(self) -> Task:
        """Task: Research flights, hotels, and transportation."""
        return Task(
            config=self.tasks_config["logistics_task"],
        )

    @task
    def itinerary_task(self) -> Task:
        """Task: Create a complete day-by-day itinerary."""
        return Task(
            config=self.tasks_config["itinerary_task"],
            # CONTEXT: This task can access the results of the 3 previous tasks
            context=[
                self.cultural_task(),
                self.gastronomy_task(),
                self.logistics_task(),
            ],
        )

    @task
    def final_writing_task(self) -> Task:
        """Task: Write the final document in Markdown."""
        return Task(
            config=self.tasks_config["final_writing_task"],
            # CONTEXT: Uses itinerary output for writing
            context=[self.itinerary_task()],
            # OUTPUT_FILE: Automatically saves result to file
            output_file="itinerary.md",
        )

    # ========================================================================

    # ========================================================================
    # CREW ASSEMBLY
    # ========================================================================
    # This method assembles all agents and tasks into a working team
    # ========================================================================

    @crew
    def crew(self) -> Crew:
        """Assembles the agent team and defines how they work together."""

        return Crew(
            # self.agents: Automatic list created by @agent decorators
            agents=self.agents,
            # self.tasks: Automatic list created by @task decorators
            tasks=self.tasks,
            # PROCESS: Defines how tasks run
            # - sequential: One after another, in order (task1 -> task2 -> task3...)
            # - hierarchical: With a manager coordinating (requires a lead agent)
            process=Process.sequential,
            # VERBOSE: Shows detailed logs of agent actions
            verbose=True,
            # Alternative: Hierarchical process (uncomment to use)
            # process=Process.hierarchical,
        )

    # ========================================================================
    # EXECUTION FLOW:
    # ========================================================================
    # 1. cultural_task -> cultural_expert_agent finds attractions
    # 2. gastronomy_task -> local_gourmet_agent finds restaurants
    # 3. logistics_task -> logistics_agent finds flights/hotels
    # 4. itinerary_task -> itinerary_planner_agent organizes everything
    # 5. final_writing_task -> travel_writer_agent writes the document
    # ========================================================================
