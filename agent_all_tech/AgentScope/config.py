"""统一配置：所有示例共享。chat 走 DeepSeek，embedding 走阿里云 MaaS，两套服务独立配置。"""
import os
from pathlib import Path

from dotenv import load_dotenv

from agentscope.credential import DeepSeekCredential, OpenAICredential
from agentscope.embedding import OpenAIEmbeddingModel
from agentscope.model import DeepSeekChatModel

# 显式加载本目录下的 .env（不依赖启动时的工作目录）。
# 已存在的真实环境变量优先，.env 只做兜底，不会覆盖。
load_dotenv(Path(__file__).with_name(".env"))

# ===== LLM：DeepSeek（OpenAI 兼容端点，也可换成 deepseek-chat）=====
MODEL = os.getenv("MODEL", "deepseek-flash")
# 认证令牌；正式项目请改用环境变量、勿提交到代码库
AUTH_TOKEN = os.getenv("DEEPSEEK_API_KEY", "sk-xxx")
BASE_URL = os.getenv("BASE_URL", "https://api.deepseek.com")

# ===== Embedding：阿里云 MaaS（OpenAI 兼容，qwen 文本向量，1024 维）=====
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen3.7-text-embedding-flash")
EMBED_TOKEN = os.getenv("ALIYUN_API_KEY", "sk-xxx")
EMBED_BASE_URL = os.getenv(
    "EMBED_BASE_URL",
    "https://{workspace}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)
EMBED_DIMS = 1024


def get_model():
    """构造 DeepSeek 聊天模型；流式输出，便于边生成边看。"""
    credential = DeepSeekCredential(api_key=AUTH_TOKEN, base_url=BASE_URL)
    return DeepSeekChatModel(credential=credential, model=MODEL, stream=True)


def get_embedding():
    """构造阿里云 qwen embedding 模型；OpenAI 兼容写法，输出 1024 维。"""
    credential = OpenAICredential(api_key=EMBED_TOKEN, base_url=EMBED_BASE_URL)
    return OpenAIEmbeddingModel(
        credential=credential,
        model=EMBED_MODEL,
        dimensions=EMBED_DIMS,
    )