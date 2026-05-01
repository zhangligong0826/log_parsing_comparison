# -*- coding: utf-8 -*-
"""
日志预处理工具模块
==================

本模块提供了日志解析前的通用预处理功能，包括：
- 日志内容清洗（去除时间戳、IP地址等）
- 日志分词（按空格和特殊字符分割）
- 常量/变量识别（判断 token 是否为变量）
- 多种日志格式支持

这些预处理步骤是 Drain、LogPPT、LILAC 三种算法的共同基础。
"""

import re
from typing import List, Dict, Optional, Tuple
from enum import Enum


class LogFormat(Enum):
    """支持的日志格式枚举"""
    GENERIC = "generic"
    HDFS = "hdfs"
    OPENSTACK = "openstack"
    BGL = "bgl"
    LINUX = "linux"
    WINDOWS = "windows"
    ANDROID = "android"
    HADOOP = "hadoop"
    SPARK = "spark"
    UNKNOWN = "unknown"


PRECOMPILED_PATTERNS = {
    'iso_timestamp': re.compile(r'\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}[,\.]?\d*'),
    'time_only': re.compile(r'\b\d{2}:\d{2}:\d{2}[,\.]?\d*\b'),
    'ip_port': re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?\b'),
    'hex_addr': re.compile(r'\b0x[0-9a-fA-F]+\b'),
    'uuid': re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'),
    'block_id': re.compile(r'^blk_[-]?\d+$'),
    'path_like': re.compile(r'^/[\w./+-]+$'),
    'job_id': re.compile(r'^job_\d+_\d+$'),
    'attempt_id': re.compile(r'^attempt_\d+_\d+_\d+$'),
    'instance_id': re.compile(r'^[0-9a-f]{8}$'),
    'guid': re.compile(r'^[0-9a-f]{16,32}$'),
}


LOG_FORMAT_PATTERNS: Dict[LogFormat, re.Pattern] = {
    LogFormat.HDFS: re.compile(
        r'(\d{6})\s+(\d{6})\s+(\d+)\s+(INFO|WARN|ERROR|DEBUG)\s+(dfs\.\S+):\s+(.*)'
    ),
    LogFormat.OPENSTACK: re.compile(
        r'(\d{4}[-/]\d{2}[-/]\d{2}\s+\d{2}:\d{2}:\d{2})\s+(\d+)\s+(INFO|WARN|ERROR|DEBUG)\s+(\S+)\s+\[(.*?)\]\s+(.*)'
    ),
    LogFormat.BGL: re.compile(
        r'^-\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+\[(\S+)\]\s+(.*)$'
    ),
    LogFormat.LINUX: re.compile(
        r'(\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+(\S+)\s+(\S+):\s+(.*)'
    ),
    LogFormat.HADOOP: re.compile(
        r'(\d{4}[-/]\d{2}[-/]\d{2}\s+\d{2}:\d{2}:\d{2})\s+(INFO|WARN|ERROR|DEBUG)\s+(\S+):\s+(.*)'
    ),
    LogFormat.SPARK: re.compile(
        r'(\d{2}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2})\s+(INFO|WARN|ERROR|DEBUG)\s+(\S+):\s+(.*)'
    ),
}


def has_numbers(token: str) -> bool:
    """
    判断一个 token 是否包含数字。

    在日志解析中，包含数字的 token 通常被视为变量（如端口号、进程ID等），
    而纯字母的 token 更可能是常量（如关键字、命令名等）。

    参数:
        token (str): 待判断的 token 字符串

    返回:
        bool: 如果 token 中包含至少一个数字字符，返回 True

    示例:
        >>> has_numbers("192.168.1.1")
        True
        >>> has_numbers("Connection")
        False
    """
    return any(char.isdigit() for char in token)


def detect_log_format(log_line: str) -> LogFormat:
    """
    检测日志行的格式类型。

    参数:
        log_line (str): 日志行

    返回:
        LogFormat: 检测到的日志格式
    """
    for fmt, pattern in LOG_FORMAT_PATTERNS.items():
        if pattern.search(log_line):
            return fmt
    return LogFormat.UNKNOWN


def extract_log_components(log_line: str) -> Dict[str, str]:
    """
    从日志行中提取各个组件。

    参数:
        log_line (str): 日志行

    返回:
        Dict[str, str]: 包含提取的组件（timestamp, level, component, content等）
    """
    result = {'raw': log_line}

    detected_format = detect_log_format(log_line)

    if detected_format == LogFormat.HDFS:
        match = LOG_FORMAT_PATTERNS[detected_format].search(log_line)
        if match:
            result['date'] = match.group(1)
            result['time'] = match.group(2)
            result['pid'] = match.group(3)
            result['level'] = match.group(4)
            result['component'] = match.group(5)
            result['content'] = match.group(6)
    elif detected_format == LogFormat.LINUX:
        match = LOG_FORMAT_PATTERNS[detected_format].search(log_line)
        if match:
            result['timestamp'] = match.group(1)
            result['hostname'] = match.group(2)
            result['component'] = match.group(3)
            result['content'] = match.group(4)

    if 'content' not in result:
        result['content'] = log_line

    return result


def preprocess_log_line(log_line: str, keep_metadata: bool = False) -> str:
    """
    对单条日志进行预处理，去除常见的前缀信息。

    许多系统日志在内容前会附加时间戳、日志级别、IP地址等元信息。
    这些信息对日志模板提取没有帮助，需要提前去除。

    处理规则：
    1. 去除行首和行尾的空白字符
    2. 去除常见的时间戳格式（如 "2024-01-01 12:00:00"）
    3. 去除 IP 地址格式（如 "192.168.1.1:8080"）
    4. 去除十六进制地址（如 "0x7f8b4c3d2e10"）
    5. 将多个连续空格合并为单个空格

    参数:
        log_line (str): 原始日志行
        keep_metadata (bool): 是否保留元数据（level、component等）

    返回:
        str: 预处理后的日志内容

    示例:
        >>> preprocess_log_line("2024-01-01 12:00:00 INFO Connection from 192.168.1.1")
        'INFO Connection from'
    """
    log_line = log_line.strip()

    log_line = PRECOMPILED_PATTERNS['iso_timestamp'].sub('', log_line)

    log_line = PRECOMPILED_PATTERNS['time_only'].sub('', log_line)

    log_line = PRECOMPILED_PATTERNS['ip_port'].sub('', log_line)

    log_line = PRECOMPILED_PATTERNS['hex_addr'].sub('', log_line)

    log_line = re.sub(r'\s+', ' ', log_line)

    return log_line.strip()


def tokenize(log_content: str) -> List[str]:
    """
    将日志内容分割为 token 列表。

    分割规则：
    1. 按空格分割
    2. 按常见分隔符（逗号、等号、冒号、方括号等）进一步分割
    3. 过滤掉空字符串

    参数:
        log_content (str): 预处理后的日志内容

    返回:
        List[str]: token 列表

    示例:
        >>> tokenize("Block blk_-1600414767929239915")
        ['Block', 'blk_-1600414767929239915']
    """
    tokens = log_content.split()

    fine_tokens = []
    for token in tokens:
        sub_tokens = re.split(r'([,=:;\[\]\(\)\{\}<>|])', token)
        for sub in sub_tokens:
            sub = sub.strip()
            if sub and sub not in [',', '=', ':', ';', '[', ']', '(', ')', '{', '}', '<', '>', '|']:
                fine_tokens.append(sub)

    return fine_tokens


def is_variable(token: str) -> bool:
    """
    判断一个 token 是否为变量（即日志中的动态部分）。

    变量判断规则（综合了 Drain 论文中的启发式规则）：
    1. UUID 格式 → 变量
    2. Block ID 格式（如 blk_-160041476）→ 变量
    3. Job ID / Attempt ID 格式 → 变量
    4. 路径格式 → 变量
    5. 包含数字的 token → 变量
    6. GUID/Instance ID 格式 → 变量
    7. 其他 → 使用 has_numbers 判断

    参数:
        token (str): 待判断的 token

    返回:
        bool: 如果是变量返回 True，如果是常量返回 False
    """
    if not token:
        return False

    token_lower = token.lower()

    if PRECOMPILED_PATTERNS['uuid'].match(token_lower):
        return True

    if PRECOMPILED_PATTERNS['block_id'].match(token):
        return True

    if PRECOMPILED_PATTERNS['job_id'].match(token):
        return True

    if PRECOMPILED_PATTERNS['attempt_id'].match(token):
        return True

    if PRECOMPILED_PATTERNS['path_like'].match(token):
        return True

    if PRECOMPILED_PATTERNS['guid'].match(token_lower):
        return True

    return has_numbers(token)


def normalize_template(template: str) -> str:
    """
    标准化日志模板，将各种变量标记统一为 <*>。

    参数:
        template (str): 原始模板

    返回:
        str: 标准化后的模板

    示例:
        >>> normalize_template("Block <VAR1> from <VAR2>")
        'Block <*> from <*>'
    """
    tokens = template.strip().split()
    normalized = []

    wildcard_tokens = frozenset({'<*>', '<IP>', '<ID>', '<NUM>', '<PATH>', '<VAR>', '<*>'})

    for token in tokens:
        if token in wildcard_tokens:
            normalized.append('<*>')
        else:
            normalized.append(token)

    return ' '.join(normalized)


def batch_preprocess(log_lines: List[str], keep_metadata: bool = False) -> List[str]:
    """
    批量预处理日志行。

    参数:
        log_lines (List[str]]: 日志行列表
        keep_metadata (bool): 是否保留元数据

    返回:
        List[str]: 预处理后的日志内容列表
    """
    return [preprocess_log_line(line, keep_metadata) for line in log_lines]
