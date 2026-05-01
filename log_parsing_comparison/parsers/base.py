# -*- coding: utf-8 -*-
"""
日志解析器抽象基类
==================

定义所有日志解析器的统一接口，确保不同解析器之间的互换性和一致性。

所有日志解析器都应该继承 BaseParser 并实现其抽象方法。
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class BaseParser(ABC):
    """
    日志解析器的抽象基类。

    所有日志解析器（Drain、LogPPT、LILAC 等）都应该继承此类，
    并实现以下抽象方法。

    属性:
        name (str): 解析器名称
        version (str): 解析器版本
    """

    def __init__(self, name: str = "BaseParser", version: str = "1.0.0"):
        """
        初始化解析器。

        参数:
            name (str): 解析器名称
            version (str): 解析器版本
        """
        self.name = name
        self.version = version
        self._total_log_count = 0

    @abstractmethod
    def parse(self, log_content: str) -> str:
        """
        解析单条日志消息。

        参数:
            log_content (str): 日志内容

        返回:
            str: 解析后的日志模板
        """
        pass

    @abstractmethod
    def parse_batch(self, log_lines: List[str]) -> Dict[str, Any]:
        """
        批量解析日志消息。

        参数:
            log_lines (List[str]): 日志行列表

        返回:
            Dict[str, Any]: 包含以下键的字典：
                - 'templates': 每条日志对应的模板列表
                - 'cluster_count': 最终的聚类/模板数量
                - 其他解析器特定的键
        """
        pass

    @abstractmethod
    def get_clusters(self) -> List[Dict]:
        """
        获取所有日志聚类信息。

        返回:
            List[Dict]: 聚类列表，每个聚类包含：
                - template: 模板字符串
                - log_count: 日志数量
                - size: token 数量
        """
        pass

    @abstractmethod
    def get_stats(self) -> Dict:
        """
        获取解析器的统计信息。

        返回:
            Dict: 包含解析统计信息
        """
        pass

    def reset(self):
        """
        重置解析器状态，清除所有缓存和统计信息。
        """
        self._total_log_count = 0

    @property
    def total_log_count(self) -> int:
        """
        获取已处理的日志总数。

        返回:
            int: 处理的日志数量
        """
        return self._total_log_count

    def __repr__(self) -> str:
        return f"{self.name}(version={self.version})"
