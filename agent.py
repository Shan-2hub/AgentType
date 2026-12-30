import json
import os
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from env import SCENARIOS, World
from knowledge import search_knowledge


class AgentConfigurationError(RuntimeError):
    pass


def run_agent(task: str, scenario_id: int = 1) -> dict:
    if not task.strip() or len(task) > 1000:
        raise ValueError("Task must contain 1-1000 non-whitespace characters.")
    if not os.getenv("OPENAI_API_KEY"):
        raise AgentConfigurationError("OPENAI_API_KEY is not configured.")
    if scenario_id not in SCENARIOS:
        raise ValueError("Unknown scenario.")

    world = World(SCENARIOS[scenario_id])
    delivered = False

    @tool
    def world_tool(
        operation: Literal["observe", "act", "search"],
        action: str = "",
        direction: str = "",
        query: str = "",
    ) -> str:
        """Observe the gridworld, perform one validated action, or search project documentation."""
        nonlocal delivered
        if operation == "observe":
            return world.look()
        if operation == "search":
            if not query.strip() or len(query) > 512:
                return "Invalid query: provide 1-512 characters."
            return search_knowledge(query)
        if operation != "act":
            return "Unsupported operation."
        if action == "move":
            if direction not in {"up", "down", "left", "right"}:
                return "Invalid direction."
        elif action in {"pick", "drop"}:
            if direction:
                return "Direction must be empty for pick and drop."
        else:
            return "Action must be move, pick, or drop."
        result = world.act(action, direction)
        if result == "DELIVERED":
            delivered = True
        return result

    tools = [world_tool]
    model = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
    ).bind_tools(tools, parallel_tool_calls=False)

    def call_model(state: MessagesState):
        return {"messages": [model.invoke(state["messages"])]}

    graph_builder = StateGraph(MessagesState)
    graph_builder.add_node("agent", call_model)
    graph_builder.add_node("tools", ToolNode(tools))
    graph_builder.set_entry_point("agent")
    graph_builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph_builder.add_edge("tools", "agent")
    graph = graph_builder.compile()

    result = graph.invoke(
        {
            "messages": [
                SystemMessage(
                    content=(
                        "You are an agent operating a small delivery gridworld. "
                        "Use world_tool to observe before acting. Complete delivery by "
                        "collecting the red key, collecting the parcel, and dropping it at "
                        "the goal. Only use the provided tool, one action at a time. "
                        "Do not claim success unless the tool returns DELIVERED."
                    )
                ),
                HumanMessage(content=task),
            ]
        },
        config={"recursion_limit": 160},
    )
    final_message = result["messages"][-1]
    return {
        "ok": delivered,
        "answer": str(final_message.content),
        "steps": world.step,
        "state": world.state(),
    }
