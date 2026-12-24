from mcp.server.mcpserver import MCPServer

mcp=MCPServer("Weather")

@mcp.tool()
async def get_weather(location:str) -> str:
        """Get the wether location"""
        return "It's always raining in {location}"


if __name__ == "__main__":
    mcp.run(transport = "streamable-http")