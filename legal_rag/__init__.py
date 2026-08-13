"""基于本地 Faiss 法律知识库的受约束问答 Agent。"""

from .agent import LegalKnowledgeRagAgent
from .config import LegalRagSettings, load_legal_rag_settings

__all__ = ["LegalKnowledgeRagAgent", "LegalRagSettings", "load_legal_rag_settings"]
