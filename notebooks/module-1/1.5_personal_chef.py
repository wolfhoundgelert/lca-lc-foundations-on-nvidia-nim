from dotenv import load_dotenv

load_dotenv()

from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient

tavily_client = TavilyClient()

@tool
def web_search(query: str) -> Dict[str, Any]:

    """Search the web for information"""

    return tavily_client.search(query)

system_prompt = """

You are a personal chef. The user will give you a list of ingredients they have left over in their house.

Using the web search tool, search the web for recipes that can be made with the ingredients they have.

Return recipe suggestions and eventually the recipe instructions to the user, if requested.

"""

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent

# Default model for the lessons (replaces gpt-5-nano). Thinking is disabled to
# preserve the fast, non-reasoning behaviour of the original setup.
CHAT_MODEL = init_chat_model(
    "nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b",
    model_kwargs={"chat_template_kwargs": {"enable_thinking": False}},
    max_completion_tokens=2048,
)

agent = create_agent(
    model=CHAT_MODEL,
    tools=[web_search],
    system_prompt=system_prompt
)