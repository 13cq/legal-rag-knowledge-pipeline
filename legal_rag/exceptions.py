"""法律 RAG 运行时异常；异常文本中不得包含密钥。"""


class LegalRagError(Exception):
    """法律 RAG 基类异常。"""


class LegalRagConfigurationError(LegalRagError):
    """配置无效或缺失。"""


class RetrievalUnavailableError(LegalRagError):
    """向量检索或重排序服务不可用。"""


class AnswerVerificationError(LegalRagError):
    """答案未通过依据校验。"""
