# -*- coding: utf-8 -*-
"""
LogPPT 日志解析算法实现
========================

论文: "LogPPT: Pre-trained Parser for Log Parsing"
作者: Jinyang Liu, Jieming Zhu, Shilin He, et al.
来源: 基于预训练 Transformer 的日志解析方法

算法核心思想：
    LogPPT 将日志解析建模为一个序列标注（Token Classification）任务。
    与 Drain 使用手工设计的相似度函数不同，LogPPT 利用预训练的语言模型
    （如 BERT/RoBERTa）来自动学习日志 token 之间的关系。
    
    具体来说：
    1. 对每条日志进行分词
    2. 将 token 序列输入预训练模型
    3. 模型对每个 token 输出一个标签：B-CONST（常量开始）、I-CONST（常量内部）、
       B-VAR（变量开始）、I-VAR（变量内部）
    4. 根据标签序列生成日志模板
    
    LogPPT 的创新点：
    - 首次将预训练语言模型应用于日志解析
    - 通过在大规模日志语料上预训练，模型能自动学习 token 的语义特征
    - 不需要手工设计相似度函数或正则表达式
    
    与 Drain 的递进关系：
    Drain → LogPPT：从手工规则到自动学习
    - Drain 用 is_variable() 判断 token 类型
    - LogPPT 用预训练模型自动判断，更准确、更泛化
    
    与 LILAC 的递进关系：
    LogPPT → LILAC：从判别式模型到生成式模型
    - LogPPT 是 token 级别的分类任务
    - LILAC 用 LLM 直接生成模板，更灵活

实现说明：
    由于原始 LogPPT 依赖特定的预训练模型和大量训练数据，
    本实现提供了一个完整的、可运行的简化版本，保留了核心架构：
    - 使用轻量级的特征提取 + 分类器替代完整预训练模型
    - 保留了 BIO 标注的模板生成逻辑
    - 可以直接运行和评测
    
    如需使用完整的预训练模型，请参考原始论文代码。
"""

import re
import math
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

from ..utils.preprocess import is_variable, has_numbers
from ..utils.config import PROJECT_ROOT
from .base import BaseParser


# ============================================================
# BIO 标注体系定义
# ============================================================
# LogPPT 使用 BIO（Begin, Inside, Outside）标注体系来标记 token 类型：
# - B-C: Begin Constant，常量 token 的开始
# - I-C: Inside Constant，常量 token 的延续
# - B-V: Begin Variable，变量 token 的开始
# - I-V: Inside Variable，变量 token 的延续
# - O: Outside，不属于任何类别（本实现中不使用）

# 标签到索引的映射
LABEL_TO_IDX = {
    'B-C': 0,  # 常量开始
    'I-C': 1,  # 常量内部
    'B-V': 2,  # 变量开始
    'I-V': 3,  # 变量内部
}

# 索引到标签的映射
IDX_TO_LABEL = {v: k for k, v in LABEL_TO_IDX.items()}


class TokenFeatureExtractor:
    """
    Token 特征提取器。
    
    在完整的 LogPPT 中，这一步由预训练 Transformer（如 BERT）完成。
    本实现使用手工特征 + 规则来模拟预训练模型的输出，以便于理解和运行。
    
    提取的特征包括：
    1. 是否包含数字
    2. 是否包含特殊字符（如 -, _, /, .）
    3. token 长度
    4. 是否全大写
    5. 是否为常见关键字
    6. 上下文特征（前后 token 的类型）
    
    这些特征综合起来可以较好地判断一个 token 是常量还是变量。
    """
    
    # 常见的日志常量关键字
    COMMON_CONSTANTS = {
        'info', 'warn', 'warning', 'error', 'debug', 'trace', 'fatal',
        'receiving', 'received', 'sending', 'sent', 'connecting', 'connected',
        'block', 'blocks', 'name', 'system', 'node', 'cluster', 'service',
        'start', 'started', 'starting', 'stop', 'stopped', 'stopping',
        'create', 'created', 'creating', 'delete', 'deleted', 'deleting',
        'update', 'updated', 'updating', 'request', 'response',
        'failed', 'failure', 'success', 'successful', 'completed',
        'from', 'to', 'for', 'in', 'on', 'at', 'with', 'by',
        'dfs', 'hdfs', 'mapreduce', 'namenode', 'datanode',
        'tcp', 'udp', 'http', 'https', 'ssh', 'ssl',
        'allocate', 'add', 'remove', 'get', 'set', 'put',
        'open', 'close', 'read', 'write', 'flush',
        'register', 'registered', 'unregister',
        'processing', 'process', 'processed',
        'exception', 'timeout', 'retry',
    }
    
    def extract_features(
        self,
        token: str,
        position: int,
        total_tokens: int,
        prev_token: Optional[str] = None,
        next_token: Optional[str] = None
    ) -> Dict:
        """
        提取单个 token 的特征。
        
        参数:
            token (str): 当前 token
            position (int): token 在序列中的位置
            total_tokens (int): 序列总长度
            prev_token (str): 前一个 token
            next_token (str): 后一个 token
        
        返回:
            Dict: 特征字典
        """
        features = {
            # === 基础特征 ===
            'has_digit': 1.0 if has_numbers(token) else 0.0,       # 是否包含数字
            'has_special_char': 1.0 if re.search(r'[-_./\\:]', token) else 0.0,  # 特殊字符
            'is_all_upper': 1.0 if token.isupper() else 0.0,       # 是否全大写
            'is_all_lower': 1.0 if token.islower() else 0.0,       # 是否全小写
            'is_alpha_only': 1.0 if token.isalpha() else 0.0,      # 是否纯字母
            'token_length': min(len(token) / 20.0, 1.0),           # 归一化长度
            'digit_ratio': sum(c.isdigit() for c in token) / max(len(token), 1),  # 数字比例
            
            # === 位置特征 ===
            'is_first': 1.0 if position == 0 else 0.0,             # 是否首 token
            'is_last': 1.0 if position == total_tokens - 1 else 0.0,  # 是否末 token
            'position_ratio': position / max(total_tokens - 1, 1),    # 位置比例
            
            # === 语义特征 ===
            'is_common_constant': 1.0 if token.lower() in self.COMMON_CONSTANTS else 0.0,  # 常见常量
            'is_path_like': 1.0 if re.match(r'^(/[\w./]+)+$', token) else 0.0,  # 路径格式
            'is_hex': 1.0 if re.match(r'^0x[0-9a-fA-F]+$', token) else 0.0,  # 十六进制
            'is_uuid': 1.0 if re.match(r'^[0-9a-f-]{20,}$', token.lower()) else 0.0,  # UUID
            'is_ip_port': 1.0 if re.match(r'^\d+\.\d+\.\d+\.\d+(:\d+)?$', token) else 0.0,  # IP:端口
            
            # === 上下文特征 ===
            'prev_has_digit': 1.0 if prev_token and has_numbers(prev_token) else 0.0,
            'next_has_digit': 1.0 if next_token and has_numbers(next_token) else 0.0,
        }
        
        return features
    
    def predict_label(self, features: Dict) -> str:
        """
        基于特征预测 token 的 BIO 标签。
        
        在完整的 LogPPT 中，这一步由预训练模型的分类头完成。
        本实现使用基于规则的分类器来模拟。
        
        判断逻辑（按优先级排序）：
        1. IP 地址、UUID、十六进制 → 变量
        2. 路径格式 → 变量
        3. 常见关键字 → 常量
        4. 纯字母且较长 → 常量
        5. 包含数字 → 变量
        6. 其他 → 常量
        
        参数:
            features (Dict): 特征字典
        
        返回:
            str: BIO 标签（'B-C', 'I-C', 'B-V', 'I-V'）
        """
        score_const = 0.0  # 常量得分
        score_var = 0.0    # 变量得分
        
        # === 变量特征权重 ===
        score_var += features['has_digit'] * 3.0        # 包含数字 → 强变量信号
        score_var += features['is_hex'] * 5.0           # 十六进制 → 强变量信号
        score_var += features['is_uuid'] * 5.0          # UUID → 强变量信号
        score_var += features['is_ip_port'] * 5.0       # IP:端口 → 强变量信号
        score_var += features['is_path_like'] * 2.0     # 路径格式 → 变量信号
        score_var += features['digit_ratio'] * 2.0      # 数字比例高 → 变量信号
        score_var += features['has_special_char'] * 0.5 # 特殊字符 → 弱变量信号
        
        # === 常量特征权重 ===
        score_const += features['is_common_constant'] * 5.0  # 常见关键字 → 强常量信号
        score_const += features['is_alpha_only'] * 2.0       # 纯字母 → 常量信号
        score_const += features['is_all_upper'] * 1.0        # 全大写 → 弱常量信号
        score_const += features['is_first'] * 0.5            # 首位 → 弱常量信号
        
        # 判断标签
        if score_var > score_const:
            return 'B-V'  # 变量
        else:
            return 'B-C'  # 常量


class LogPPTParser(BaseParser):
    """
    LogPPT 日志解析器。

    LogPPT 将日志解析建模为序列标注任务，使用预训练模型对每个 token
    进行分类（常量/变量），然后根据分类结果生成日志模板。

    参数:
        context_window (int): 上下文窗口大小，用于提取前后 token 的特征。
                            默认为 2，表示考虑前后各 2 个 token。
        use_bert (bool): 是否使用 BERT 模型（需要安装 transformers 库）。
                       默认为 False，使用基于规则的分类器。

    使用示例:
        >>> parser = LogPPTParser()
        >>> result = parser.parse("Block blk_-1600414767929239915 from src")
        >>> print(result)
        'Block <*> from src'
    """

    def __init__(self, context_window: int = 2, use_bert: bool = False):
        """
        初始化 LogPPT 解析器。

        参数:
            context_window (int): 上下文窗口大小
            use_bert (bool): 是否使用 BERT 模型
        """
        super().__init__(name="LogPPT", version="1.0")
        self.context_window = context_window
        self.use_bert = use_bert
        self.feature_extractor = TokenFeatureExtractor()

        # 模板缓存：避免重复计算相同日志的模板
        self.template_cache: Dict[str, str] = {}

        self._total_log_count = 0
        self.total_cluster_count = 0

        # 已发现的模板集合
        self.discovered_templates: Dict[str, int] = defaultdict(int)
    
    def _tokenize_with_context(
        self,
        log_content: str
    ) -> List[Tuple[str, Optional[str], Optional[str], int, int]]:
        """
        对日志内容进行分词，并为每个 token 提取上下文信息。
        
        参数:
            log_content (str): 日志内容
        
        返回:
            List[Tuple]: 每个元素为 (token, prev_token, next_token, position, total)
        """
        tokens = log_content.strip().split()
        total = len(tokens)
        
        result = []
        for i, token in enumerate(tokens):
            prev_token = tokens[i - 1] if i > 0 else None
            next_token = tokens[i + 1] if i < total - 1 else None
            result.append((token, prev_token, next_token, i, total))
        
        return result
    
    def _predict_labels(self, tokens_with_context: List[Tuple]) -> List[str]:
        """
        对 token 序列进行 BIO 标签预测。
        
        在完整的 LogPPT 中，这一步将 token 序列输入预训练 BERT 模型，
        通过分类头输出每个 token 的标签。
        
        本实现使用特征提取器 + 规则分类器来模拟这一过程。
        
        参数:
            tokens_with_context (List[Tuple]): 带上下文的 token 列表
        
        返回:
            List[str]: BIO 标签列表
        """
        labels = []
        for token, prev_token, next_token, position, total in tokens_with_context:
            # 提取特征
            features = self.feature_extractor.extract_features(
                token=token,
                position=position,
                total_tokens=total,
                prev_token=prev_token,
                next_token=next_token
            )
            
            # 预测标签
            label = self.feature_extractor.predict_label(features)
            labels.append(label)
        
        return labels
    
    def _labels_to_template(
        self,
        tokens: List[str],
        labels: List[str]
    ) -> str:
        """
        将 BIO 标签序列转换为日志模板。
        
        转换规则：
        - B-C / I-C → 保留原始 token（常量）
        - B-V / I-V → 替换为 <*>（变量）
        
        参数:
            tokens (List[str]): 原始 token 列表
            labels (List[str]): BIO 标签列表
        
        返回:
            str: 日志模板字符串
        """
        template_tokens = []
        for token, label in zip(tokens, labels):
            if label in ('B-C', 'I-C'):
                template_tokens.append(token)  # 常量保留
            else:
                template_tokens.append('<*>')   # 变量替换
        
        return ' '.join(template_tokens)
    
    def _normalize_template(self, template: str) -> str:
        """
        归一化模板，合并相邻的 <*>。
        
        例如: "Block <*> <*> from" → "Block <*> from"
        
        参数:
            template (str): 原始模板
        
        返回:
            str: 归一化后的模板
        """
        tokens = template.split()
        normalized = []
        prev_wildcard = False
        
        for token in tokens:
            if token == '<*>':
                if not prev_wildcard:
                    normalized.append(token)
                prev_wildcard = True
            else:
                normalized.append(token)
                prev_wildcard = False
        
        return ' '.join(normalized)
    
    def parse(self, log_content: str) -> str:
        """
        解析单条日志消息。
        
        解析流程：
        1. 检查缓存，如果已解析过则直接返回
        2. 对日志进行分词
        3. 使用模型预测每个 token 的 BIO 标签
        4. 根据标签生成模板
        5. 归一化模板
        6. 缓存并返回结果
        
        参数:
            log_content (str): 日志内容
        
        返回:
            str: 日志模板字符串
        """
        content = log_content.strip()
        if not content:
            return ''
        
        # 检查缓存
        if content in self.template_cache:
            template = self.template_cache[content]
            self.discovered_templates[template] += 1
            self._total_log_count += 1
            return template
        
        # 步骤1: 分词（带上下文）
        tokens_with_context = self._tokenize_with_context(content)
        tokens = [t[0] for t in tokens_with_context]
        
        # 步骤2: 预测 BIO 标签
        labels = self._predict_labels(tokens_with_context)
        
        # 步骤3: 生成模板
        template = self._labels_to_template(tokens, labels)
        
        # 步骤4: 归一化模板
        template = self._normalize_template(template)
        
        # 缓存结果
        self.template_cache[content] = template
        self.discovered_templates[template] += 1
        self._total_log_count += 1
        self.total_cluster_count = len(self.discovered_templates)
        
        return template
    
    def parse_batch(self, log_lines: List[str]) -> Dict[str, List[str]]:
        """
        批量解析日志消息。
        
        参数:
            log_lines (List[str]): 日志行列表
        
        返回:
            Dict[str, List[str]]: 包含 'templates' 和 'cluster_count'
        """
        templates = []
        for line in log_lines:
            template = self.parse(line)
            templates.append(template)
        
        return {
            'templates': templates,
            'cluster_count': self.total_cluster_count
        }
    
    def get_clusters(self) -> List[Dict]:
        """
        获取所有日志聚类信息。
        
        返回:
            List[Dict]: 聚类列表
        """
        clusters = []
        for template, count in self.discovered_templates.items():
            clusters.append({
                'template': template,
                'log_count': count,
                'size': len(template.split())
            })
        
        clusters.sort(key=lambda x: x['log_count'], reverse=True)
        return clusters
    
    def get_stats(self) -> Dict:
        """
        获取解析器的统计信息。
        
        返回:
            Dict: 统计信息
        """
        return {
            'total_log_count': self.total_log_count,
            'total_cluster_count': self.total_cluster_count
        }


if __name__ == '__main__':
    # ============================================================
    # 演示：使用 LogPPT 解析日志
    # ============================================================
    print("=" * 60)
    print("LogPPT 日志解析算法演示")
    print("=" * 60)
    
    # 示例日志数据
    sample_logs = [
        "081104 080000 325 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1600414767929239915 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
        "081104 080000 326 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1600414767929239916 src: /10.250.19.103:54107 dest: /10.250.19.103:50010",
        "081104 080000 327 WARN dfs.DataNode$DataXceiver: Failed to connect to /10.250.19.104:50010",
        "081104 080000 328 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/sort/input/part-00000. blk_-1600414767929239917",
        "081104 080000 329 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1600414767929239918 src: /10.250.19.105:54108 dest: /10.250.19.105:50010",
    ]
    
    # 创建 LogPPT 解析器
    parser = LogPPTParser()
    
    # 逐条解析
    print("\n--- 逐条解析结果 ---")
    for log in sample_logs:
        template = parser.parse(log)
        print(f"日志: {log[:80]}...")
        print(f"模板: {template}")
        print("-" * 60)
    
    # 输出聚类结果
    print("\n--- 最终聚类结果 ---")
    clusters = parser.get_clusters()
    for i, cluster in enumerate(clusters):
        print(f"聚类 {i+1}: [{cluster['log_count']} 条日志]")
        print(f"  模板: {cluster['template']}")
    
    # 输出统计信息
    print("\n--- 统计信息 ---")
    stats = parser.get_stats()
    print(f"总日志数: {stats['total_log_count']}")
    print(f"总聚类数: {stats['total_cluster_count']}")
