import asyncio
import os

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()


async def main():

    llm = ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url=os.getenv("OPENROUTER_BASE_URL"),
        max_tokens=2000
    )

    client = MultiServerMCPClient(
    {
        "filesystem": {
            "transport": "stdio",
            "command": "npx",
            "args": [
                "-y",
                "@modelcontextprotocol/server-filesystem",
                "./"
            ]
        },

        "websearch": {
            "transport": "stdio",
            "command": "npx",
            "args": [
                "-y",
                "duckduckgo-mcp-server"
            ]
        }
    }
)

    tools = await client.get_tools()

    agent = create_agent(
        model=llm,
        tools=tools
        
    )

    print("Filesystem MCP Agent")
    print("Type 'exit' to quit.\n")

    while True:

        query = input("You: ")

        if query.lower() == 404:
            break

        response = await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": query
                    }
                ]
            }
        )

        print("\nAssistant:")
        print(response["messages"][-1].content)
        print()


asyncio.run(main())


# run command 
# .\.venv\Scripts\python.exe .\file_sys_MCP.py