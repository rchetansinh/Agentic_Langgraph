from mcp.server.mcpserver import MCPServer

mcp=MCPServer("Math")

@mcp.tool()
def add(a:int,b:int)->int:
    """
    _summary_
    Add to numbers
    """
    return a + b

@mcp.tool()
def multiple(a:int,b: int)-> int:
    """Nultiply two numbers"""
    return a * b 


## The Transport= "stdio" argumenr tells the server to :
# User standard input/output(stdin/stdout to receive to tool funcation calls)

if __name__ == "__main__":
    mcp.run(trasnport = "stdio")