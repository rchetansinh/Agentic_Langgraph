from langchain.mcp import MCPAdapter
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

import asyncio
import os

load_dotenv()

async def main():
    config = {
        "mcpServers": {
            "math": {
                "command": "python",
                "args": ["mathserver.py"],  # use absolute path
            },
            "weather": {
                "url": "http://localhost:8000/mcp",
            },
        }
    }

    async with MCPAdapter(config) as adapter:
        tools = await adapter.list_tools()

        model = init_chat_model(model=os.getenv("MODEL_NAME"))
        agent = create_agent(model=model, tools=tools)

        math_response = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "what is 3 plus 5 * 12 ?"}]}
        )
        print(math_response["messages"][-1].content
              )


        wether_response = await agent.ainvoke(
            {"messages" : [{"role" : "user","content" : "what is weather in india ?"}]}
        )

        print(wether_response["messages"][-1].content)

asyncio.run(main())   