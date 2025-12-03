import os
from typing import TypedDict, List
from dotenv import load_dotenv
import kagglehub

from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

from PlantCareCard import PlantCareCard


def setup_environment():
    """Handles API key setup and dataset downloads."""
    _ = load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in .env file or environment variables.")

    if not os.environ.get("TAVILY_API_KEY"):
        print("Error: TAVILY_API_KEY not found.")

    # Download dataset
    try:
        path = kagglehub.dataset_download("yudhaislamisulistya/plants-type-datasets")
        print(f"Path to dataset files: {path}")
    except Exception as e:
        print(f"Warning: Could not download dataset ({e}). Continuing...")




class PlantCareState(TypedDict):
    """State dictionary passed between graph nodes."""
    plant_name: str
    search_results: List[str]
    care_card: PlantCareCard


def classify_plant_image(image_path: str) -> str:
    """Simulates the plant classification model."""
    print(f"[Classifier]: Simulating model prediction for {image_path}...")
    filename = image_path.lower()

    if "aloe" in filename:
        return "Aloe Vera"
    elif "peace_lily" in filename:
        return "Peace Lily"
    elif "snake_plant" in filename:
        return "Snake Plant"
    elif "rose" in filename:
        return "Rose"
    else:
        return "Unknown Plant"


def get_prompts():
    """Returns the neccessary prompts."""
    system_prompt = """
    You are a world-class botanist and expert gardener.
    Your task is to provide a detailed, accurate, and helpful plant care data card
    for the given plant.
    You will be given the plant's name and a set of web search results to help you.
    Base your answer only on the provided search results and your internal knowledge.
    Generate the most accurate and helpful care card possible.
    """

    human_prompt = """
    Please generate a Plant Care Card for the following plant:

    **Plant Name:**
    {plant_name}

    **Web Search Context:**
    <context>
    {search_results}
    </context>
    """

    return ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", human_prompt)
    ])


# --- 4. Graph Construction ---
def create_plant_care_graph():
    """
    Initializes models, tools, and builds the StateGraph.
    Returns the compiled graph executable.
    """
    # Initialize Tools & Models
    model_name = "gpt-4o"
    llm = ChatOpenAI(model=model_name, temperature=0)
    structured_llm = llm.with_structured_output(PlantCareCard)
    search_tool = TavilySearch(max_results=3)
    prompt_template = get_prompts()

    def research_node(state: PlantCareState):
        print("--- [Node]: Running Researcher ---")
        plant_name = state['plant_name']
        results = search_tool.invoke(f"Detailed plant care guide for {plant_name}")
        return {"search_results": results}

    def generate_node(state: PlantCareState):
        print("--- [Node]: Running Generator ---")
        plant_name = state['plant_name']
        search_results = state['search_results']

        formatted_prompt = prompt_template.invoke({
            "plant_name": plant_name,
            "search_results": search_results
        })

        care_card = structured_llm.invoke(formatted_prompt)
        return {"care_card": care_card}

    graph_builder = StateGraph(PlantCareState)

    graph_builder.add_node("researcher", research_node)
    graph_builder.add_node("generator", generate_node)

    graph_builder.set_entry_point("researcher")
    graph_builder.add_edge("researcher", "generator")
    graph_builder.add_edge("generator", END)

    return graph_builder.compile()


# -- The actual initialization

setup_environment()
graph_app = create_plant_care_graph()

def get_plant_care_plan(plant_name: str):
    """
    The API will call this function.
    It runs the graph and returns the raw Pydantic object.
    """
    print(f"--- [Agent]: Processing request for {plant_name} ---")

    initial_state = {"plant_name": plant_name}
    result = graph_app.invoke(initial_state)

    return result.get('care_card')