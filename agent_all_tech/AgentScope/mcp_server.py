"""
本地 stdio MCP server（mcp 2.x MCPServer），对外暴露两个只读小工具。
由 component_06_mcp.py 通过 StdioMCPConfig 以子进程方式拉起。
"""

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

server = MCPServer("demo-calc")


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def add(a: int, b: int) -> int:
    """两个整数相加，返回和。"""
    return a + b


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def greet(name: str) -> str:
    """向指定名字的人打个招呼。"""
    return f"你好，{name}！欢迎使用本地 MCP 服务。"


if __name__ == "__main__":
    server.run("stdio")  # 阻塞在 stdio 协议上，由 MCP client 驱动