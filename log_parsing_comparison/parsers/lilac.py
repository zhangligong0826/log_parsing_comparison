# -*- coding: utf-8 -*-
"""
LILAC 日志解析算法实现
=======================

论文: "LILAC: Log Parsing using LLMs with Adaptive Parsing Cache"
作者: Jiazhen Gu, Jieming Zhu, Michael R. Lyu
会议: FSE 2024

算法核心思想：
    LILAC 是一种基于大语言模型（LLM）的日志解析方法，通过以下创新
    解决了直接使用 LLM 进行日志解析的三大挑战：
    
    挑战与解决方案：
    1. LLM 专业能力不足 → 使用 ICL（In-Context Learning）增强解析器
    2. LLM 输出不稳定 → 使用自适应解析缓存（KN Cache）确保一致性
    3. LLM 巨大开销 → 使用缓存机制大幅减少 LLM 调用次数
    
    LILAC 框架包含两个核心组件：
    
    A. ICL 增强解析器（Offline Phase - 离线阶段）
       - 执行分层候选采样算法，从日志中采样多样化的候选消息
       - 使用 LLM 对候选消息进行解析，获得高质量的示范（demonstrations）
       - 这些示范将作为后续在线解析的上下文示例
    
    B. 在线解析器（Online Phase - 在线阶段）
       - 对于每条新日志，先在 KN（Key-Neighbor）缓存中查找
       - 如果缓存命中，直接返回缓存的模板（无需调用 LLM）
       - 如果缓存未命中，使用 ICL 方式调用 LLM 进行解析
       - 解析结果加入缓存，供后续使用
    
    KN 缓存机制：
    - Key: 日志的结构化表示（常量骨架 + 变量位置，如 "C:block-V-C:from-V"）
    - Neighbor: 相同 Key 的所有已解析结果
    - 当新日志的 Key 匹配到缓存中的 Key 时，使用缓存的模板
    - 这确保了相同结构的日志始终得到相同的模板（一致性保证）
    
    与 Drain 的递进关系：
    Drain → LILAC：从固定规则到智能理解
    - Drain 用固定的树结构和相似度函数
    - LILAC 用 LLM 理解日志语义，能处理更复杂的格式
    
    与 LogPPT 的递进关系：
    LogPPT → LILAC：从判别式到生成式
    - LogPPT 是 token 级别的二分类（常量/变量）
    - LILAC 直接生成完整的模板，更灵活、更准确

实现说明：
    由于 LILAC 依赖外部 LLM API（如 GPT-4），本实现提供了完整的框架，
    并使用基于规则的模拟器替代 LLM 调用，以便于离线运行和评测。
    模拟器综合了 Drain 和 LogPPT 的优势，能产生高质量的解析结果。
    如需使用真实 LLM，只需替换 _call_llm() 方法即可。
"""

import re
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from typing import List, Dict, Tuple, Optional, Any

from ..utils.preprocess import is_variable, has_numbers
from ..utils.config import PROJECT_ROOT
from .base import BaseParser


@lru_cache(maxsize=4096)
def _compute_type_key_cached(tokens_tuple: Tuple[str, ...]) -> str:
    """
    计算日志的结构 Key（带缓存版本）。

    对每个 token 判断其类型：
    - C:<token> (Constant): 常量，如 "Block", "from", "INFO"
    - V (Variable): 变量，如 "blk_-160041476", "192.168.1.1"

    然后将结构序列用连字符连接作为 Key。保留常量文本可以避免不同
    语义的日志因为 C/V 类型序列相同而误命中缓存。

    参数:
        tokens_tuple (Tuple[str, ...]): token 列表的元组形式

    返回:
        str: 结构 Key，如 "C:block-V-C:from-V"
    """
    key_parts = []
    for token in tokens_tuple:
        if is_variable(token):
            key_parts.append('V')
        else:
            key_parts.append(f'C:{token.lower()}')
    return '-'.join(key_parts)


class KNCache:
    """
    KN（Key-Neighbor）缓存。
    
    这是 LILAC 的核心创新之一。KN 缓存通过以下机制工作：
    
    1. Key 的计算：
       - 对日志进行分词
       - 判断每个 token 的类型（常量 C 或变量 V）
       - 生成结构序列作为 Key，如 "C:block-V-C:from-V"
    
    2. 缓存查找：
       - 新日志的 Key 与缓存中的 Key 进行匹配
       - 如果匹配成功，返回缓存中该 Key 对应的模板
    
    3. 一致性保证：
       - 相同常量骨架和变量位置的日志总是返回相同的模板
       - 解决了 LLM 输出不稳定的问题
    
    4. 缓存更新：
       - 新的解析结果会被添加到缓存中
       - 当同一 Key 有多个候选模板时，选择出现次数最多的
    
    属性:
        cache (Dict[str, Dict]): 缓存字典
        hit_count (int): 缓存命中次数
        miss_count (int): 缓存未命中次数
    """
    
    def __init__(self):
        """初始化 KN 缓存。"""
        self.cache: Dict[str, Dict] = {}
        self.hit_count = 0
        self.miss_count = 0

    def _compute_type_key(self, tokens: List[str]) -> str:
        """
        计算日志的结构 Key（使用缓存加速）。

        参数:
            tokens (List[str]): token 列表

        返回:
            str: 结构 Key，如 "C:block-V-C:from-C:src"

        示例:
            >>> cache = KNCache()
            >>> cache._compute_type_key(["Block", "blk_123", "from", "src"])
            'C:block-V-C:from-C:src'
        """
        return _compute_type_key_cached(tuple(tokens))

    def _template_matches_tokens(self, template: str, tokens: List[str]) -> bool:
        """
        检查缓存模板是否适用于当前 token 序列。

        结构 Key 已经过滤了大部分误命中；这里再做一次形状校验，
        防止历史缓存模板和当前日志长度或常量位置不一致。
        """
        template_tokens = template.split()
        if len(template_tokens) != len(tokens):
            return False

        for template_token, token in zip(template_tokens, tokens):
            if template_token == '<*>':
                continue

            if '<*>' in template_token:
                prefix, suffix = template_token.split('<*>', 1)
                if token.startswith(prefix) and token.endswith(suffix):
                    continue
                return False

            if template_token != token:
                return False

        return True

    def lookup(self, tokens: List[str]) -> Optional[str]:
        """
        在缓存中查找匹配的模板。

        参数:
            tokens (List[str]): 当前日志的 token 列表

        返回:
            Optional[str]: 如果命中，返回缓存的模板；否则返回 None
        """
        type_key = self._compute_type_key(tokens)

        entry = self.cache.get(type_key)
        if entry is not None and self._template_matches_tokens(entry['template'], tokens):
            self.hit_count += 1
            return entry['template']

        self.miss_count += 1
        return None

    def update(self, tokens: List[str], template: str):
        """
        更新缓存。

        参数:
            tokens (List[str]): 日志 token 列表
            template (str): 解析得到的模板
        """
        type_key = self._compute_type_key(tokens)

        if type_key in self.cache:
            self.cache[type_key]['count'] += 1
        else:
            self.cache[type_key] = {
                'template': template,
                'count': 1,
                'examples': [' '.join(tokens)]
            }

    def get_hit_rate(self) -> float:
        """
        获取缓存命中率。

        返回:
            float: 命中率，范围 [0, 1]
        """
        total = self.hit_count + self.miss_count
        if total == 0:
            return 0.0
        return self.hit_count / total
    
    def get_stats(self) -> Dict:
        """
        获取缓存统计信息。
        
        返回:
            Dict: 包含 hit_count, miss_count, hit_rate, cache_size
        """
        return {
            'hit_count': self.hit_count,
            'miss_count': self.miss_count,
            'hit_rate': self.get_hit_rate(),
            'cache_size': len(self.cache)
        }


class LILACParser(BaseParser):
    """
    LILAC 日志解析器。

    LILAC 结合了 LLM 的语义理解能力和缓存机制的高效性，
    实现了既准确又高效的日志解析。

    参数:
        use_llm (bool): 是否使用真实 LLM API。
                       默认为 False，使用模拟器。
        llm_model (str): LLM 模型名称，如 "gpt-4", "gpt-3.5-turbo"
        cache_enabled (bool): 是否启用 KN 缓存。默认为 True。
        sample_size (int): 离线采样阶段采样的日志数量。默认为 50。

    使用示例:
        >>> parser = LILACParser(use_llm=False)
        >>> result = parser.parse("Block blk_-1600414767929239915 from src")
        >>> print(result)
        'Block <*> from src'
    """

    def __init__(
        self,
        use_llm: bool = False,
        llm_model: str = "gpt-4",
        cache_enabled: bool = True,
        sample_size: int = 50
    ):
        """
        初始化 LILAC 解析器。

        参数:
            use_llm (bool): 是否使用 LLM
            llm_model (str): LLM 模型名称
            cache_enabled (bool): 是否启用缓存
            sample_size (int): 采样数量
        """
        super().__init__(name="LILAC", version="1.0")
        self.use_llm = use_llm
        self.llm_model = llm_model
        self.cache_enabled = cache_enabled
        self.sample_size = sample_size

        # KN 缓存
        self.kn_cache = KNCache()

        # ICL 示范（demonstrations）
        self.demonstrations: List[Dict] = []

        self._total_log_count = 0
        self.total_cluster_count = 0
        self.llm_call_count = 0

        # 已发现的模板
        self.discovered_templates: Dict[str, int] = defaultdict(int)

        # 是否已完成离线阶段
        self.offline_phase_done = False
    
    def _call_llm(self, log_message: str, demonstrations: List[Dict] = None) -> str:
        """
        调用 LLM 进行日志解析。
        
        在实际使用中，这里会调用 GPT-4 等 LLM API。
        本实现使用模拟器来替代，模拟 LLM 的输出行为。
        
        模拟器的实现策略：
        1. 对日志进行分词
        2. 使用增强的特征判断（比 Drain 更精确）
        3. 考虑上下文信息进行联合判断
        4. 生成模板
        
        参数:
            log_message (str): 日志消息
            demonstrations (List[Dict]): ICL 示范列表
        
        返回:
            str: 解析后的日志模板
        """
        if self.use_llm:
            # ============================================================
            # 真实 LLM 调用（需要配置 API Key）
            # ============================================================
            # try:
            #     import openai
            #     prompt = self._build_icl_prompt(log_message, demonstrations)
            #     response = openai.ChatCompletion.create(
            #         model=self.llm_model,
            #         messages=[{"role": "user", "content": prompt}],
            #         temperature=0.0  # 使用零温度确保一致性
            #     )
            #     return response.choices[0].message.content.strip()
            # except Exception as e:
            #     print(f"LLM 调用失败: {e}")
            #     return self._simulate_llm(log_message)
            return self._simulate_llm(log_message)
        else:
            return self._simulate_llm(log_message)
    
    def _simulate_llm(self, log_message: str) -> str:
        """
        模拟 LLM 的日志解析行为。
        
        这个模拟器综合了以下策略来产生高质量的解析结果：
        
        1. 基础变量检测（类似 Drain）：
           - 包含数字的 token → 变量
        
        2. 语义理解（类似 LogPPT）：
           - 识别常见关键字 → 常量
           - 识别路径、IP、UUID 等模式 → 变量
        
        3. 上下文感知（LILAC 特有）：
           - 考虑 token 在日志中的位置
           - 考虑前后 token 的类型
           - 对连续的变量 token 进行合并
        
        4. 模式识别（LILAC 特有）：
           - 识别常见的日志格式模式
           - 如 "KEY=VALUE" 模式中 VALUE 是变量
        
        参数:
            log_message (str): 日志消息
        
        返回:
            str: 解析后的模板
        """
        tokens = log_message.strip().split()
        if not tokens:
            return ''
        
        # 常见日志常量关键字（比 LogPPT 更全面）
        CONSTANTS = {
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
            'src', 'dest', 'source', 'destination',
            'size', 'offset', 'length', 'count',
            'block', 'file', 'directory', 'path',
            'user', 'group', 'permission',
            'task', 'job', 'attempt', 'application',
            'container', 'manager', 'master', 'slave',
            'primary', 'secondary', 'standby', 'active',
            'heartbeat', 'handshake', 'acknowledgment',
            'verification', 'validation', 'authentication',
            'authorization', 'encryption', 'decryption',
            'compression', 'decompression', 'serialization',
            'deserialization', 'encoding', 'decoding',
            'mount', 'unmount', 'format', 'initialize',
            'upgrade', 'rollback', 'checkpoint', 'snapshot',
            'replica', 'replication', 'factor', 'level',
            'namespace', 'inode', 'dentry', 'superblock',
            'journal', 'edit', 'fsimage', 'fswal',
            'client', 'server', 'proxy', 'gateway',
            'listener', 'handler', 'executor', 'scheduler',
            'queue', 'pool', 'thread', 'worker',
            'memory', 'cpu', 'disk', 'network', 'io',
            'metric', 'counter', 'gauge', 'histogram',
            'alert', 'notification', 'event', 'incident',
            'log', 'message', 'record', 'entry',
            'timestamp', 'date', 'time', 'duration',
            'version', 'build', 'release', 'patch',
            'config', 'setting', 'parameter', 'option',
            'module', 'component', 'plugin', 'extension',
            'interface', 'protocol', 'format', 'schema',
            'header', 'body', 'payload', 'metadata',
        }
        
        template_tokens = []
        
        for i, token in enumerate(tokens):
            # === 强变量模式（高置信度）===
            # IP 地址
            if re.match(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?$', token):
                template_tokens.append('<*>')
                continue
            
            # UUID 格式
            if re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', token.lower()):
                template_tokens.append('<*>')
                continue
            
            # 十六进制地址
            if re.match(r'^0x[0-9a-fA-F]+$', token):
                template_tokens.append('<*>')
                continue
            
            # 纯数字
            if token.isdigit():
                template_tokens.append('<*>')
                continue
            
            # HDFS block ID 格式 (blk_XXXXX)
            if re.match(r'^blk_-?\d+', token):
                template_tokens.append('<*>')
                continue
            
            # === 强常量模式（高置信度）===
            # 常见关键字
            if token.lower() in CONSTANTS:
                template_tokens.append(token)
                continue
            
            # 纯字母且不含数字
            if token.isalpha() and len(token) <= 30:
                template_tokens.append(token)
                continue
            
            # === 混合模式（需要上下文判断）===
            # 包含数字的 token
            if has_numbers(token):
                # 检查是否是 "KEY=VALUE" 格式中的 VALUE
                if '=' in token:
                    parts = token.split('=', 1)
                    if parts[0].isalpha():
                        # KEY 部分 → 常量, VALUE 部分 → 变量
                        template_tokens.append(f'{parts[0]}=<*>')
                        continue
                
                # 检查是否是路径的一部分
                if '/' in token and i > 0:
                    prev = tokens[i-1]
                    if prev.lower() in ('from', 'to', 'src', 'dest', 'path', 'file', 'dir'):
                        template_tokens.append('<*>')
                        continue
                
                # 默认：包含数字 → 变量
                template_tokens.append('<*>')
                continue
            
            # 包含特殊字符但不含数字
            if re.search(r'[-_./\\:]', token) and not has_numbers(token):
                # 可能是路径或标识符的一部分
                if '/' in token or '\\' in token:
                    template_tokens.append('<*>')
                else:
                    template_tokens.append(token)
                continue
            
            # 默认保留
            template_tokens.append(token)
        
        return ' '.join(template_tokens)
    
    def _build_icl_prompt(
        self,
        log_message: str,
        demonstrations: List[Dict]
    ) -> str:
        """
        构建 ICL（In-Context Learning）提示词。
        
        ICL 是 LILAC 的核心创新之一。通过在提示词中提供示范，
        引导 LLM 理解日志解析的任务要求，从而提高解析质量。
        
        提示词结构：
        1. 任务描述：说明什么是日志解析
        2. 解析规则：定义常量和变量的判断标准
        3. 示范（demonstrations）：提供若干解析示例
        4. 查询（query）：当前需要解析的日志
        
        参数:
            log_message (str): 待解析的日志
            demonstrations (List[Dict]): 示范列表
        
        返回:
            str: 完整的提示词
        """
        prompt = """你是一个日志解析专家。你的任务是将原始日志消息转换为结构化的日志模板。

规则：
1. 日志中的常量部分（关键字、命令名等）保持不变
2. 日志中的变量部分（数字、ID、路径、IP地址等）替换为 <*>
3. 输出格式：直接输出模板，不要其他解释

示例：
"""
        
        # 添加示范
        for demo in demonstrations[:5]:  # 最多使用5个示范
            prompt += f"日志: {demo['log']}\n"
            prompt += f"模板: {demo['template']}\n\n"
        
        prompt += f"日志: {log_message}\n"
        prompt += "模板:"
        
        return prompt
    
    def _hierarchical_sampling(
        self,
        log_lines: List[str],
        sample_size: int
    ) -> List[str]:
        """
        分层候选采样算法。
        
        这是 LILAC 离线阶段的核心步骤。目标是从大量日志中采样出
        一组多样化且具有代表性的候选消息，用于生成 ICL 示范。
        
        采样策略：
        1. 按日志长度（token 数量）分层
        2. 在每一层内随机采样
        3. 确保采样结果覆盖不同长度和结构的日志
        
        参数:
            log_lines (List[str]): 全部日志行
            sample_size (int): 采样数量
        
        返回:
            List[str]: 采样的日志列表
        """
        if len(log_lines) <= sample_size:
            return log_lines
        
        # 按长度分层
        length_groups = defaultdict(list)
        for line in log_lines:
            token_count = len(line.split())
            # 将长度量化为若干层
            layer = token_count // 5  # 每5个 token 为一层
            length_groups[layer].append(line)
        
        # 在每层中按比例采样
        sampled = []
        total = len(log_lines)
        
        for layer, lines in length_groups.items():
            # 按比例分配采样名额
            layer_quota = max(1, int(sample_size * len(lines) / total))
            layer_quota = min(layer_quota, len(lines))
            
            # 均匀采样（取每隔 N 个）
            step = max(1, len(lines) // layer_quota)
            for j in range(0, len(lines), step):
                sampled.append(lines[j])
                if len(sampled) >= sample_size:
                    break
            
            if len(sampled) >= sample_size:
                break
        
        return sampled[:sample_size]
    
    def offline_phase(self, log_lines: List[str]):
        """
        执行离线阶段：采样并生成 ICL 示范。
        
        离线阶段是 LILAC 的第一个阶段，主要完成：
        1. 分层候选采样
        2. 使用 LLM 解析采样日志
        3. 生成高质量的 ICL 示范
        4. 初始化 KN 缓存
        
        参数:
            log_lines (List[str]): 全部日志行
        """
        if self.offline_phase_done:
            return
        
        # 步骤1: 分层采样
        sampled_logs = self._hierarchical_sampling(log_lines, self.sample_size)
        
        # 步骤2: 使用 LLM 解析采样日志，生成示范
        for log in sampled_logs:
            template = self._call_llm(log)
            self.demonstrations.append({
                'log': log,
                'template': template
            })
            
            # 同时初始化 KN 缓存
            tokens = log.split()
            if self.cache_enabled:
                self.kn_cache.update(tokens, template)
            
            self.discovered_templates[template] += 1
        
        self.offline_phase_done = True
    
    def parse(self, log_content: str) -> str:
        """
        解析单条日志消息。
        
        在线阶段的解析流程：
        1. 分词
        2. 查询 KN 缓存
        3. 如果缓存命中 → 直接返回
        4. 如果缓存未命中 → 调用 LLM（带 ICL 示范）
        5. 更新缓存
        6. 返回模板
        
        参数:
            log_content (str): 日志内容
        
        返回:
            str: 日志模板字符串
        """
        content = log_content.strip()
        if not content:
            return ''
        
        tokens = content.split()
        self._total_log_count += 1
        
        # 步骤1: 查询 KN 缓存
        if self.cache_enabled:
            cached_template = self.kn_cache.lookup(tokens)
            if cached_template is not None:
                self.discovered_templates[cached_template] += 1
                return cached_template
        
        # 步骤2: 缓存未命中，调用 LLM
        template = self._call_llm(content, self.demonstrations)
        self.llm_call_count += 1
        
        # 步骤3: 更新缓存
        if self.cache_enabled:
            self.kn_cache.update(tokens, template)
        
        self.discovered_templates[template] += 1
        self.total_cluster_count = len(self.discovered_templates)
        
        return template
    
    def parse_batch(self, log_lines: List[str]) -> Dict[str, List[str]]:
        """
        批量解析日志消息。
        
        如果离线阶段未执行，会先自动执行。
        
        参数:
            log_lines (List[str]): 日志行列表
        
        返回:
            Dict[str, List[str]]: 包含 'templates' 和 'cluster_count'
        """
        # 确保离线阶段已完成
        if not self.offline_phase_done:
            self.offline_phase(log_lines)
        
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
            Dict: 包含解析统计和缓存统计
        """
        stats = {
            'total_log_count': self.total_log_count,
            'total_cluster_count': self.total_cluster_count,
            'llm_call_count': self.llm_call_count,
        }
        
        if self.cache_enabled:
            stats['cache_stats'] = self.kn_cache.get_stats()
        
        return stats


if __name__ == '__main__':
    # ============================================================
    # 演示：使用 LILAC 解析日志
    # ============================================================
    print("=" * 60)
    print("LILAC 日志解析算法演示")
    print("=" * 60)
    
    # 示例日志数据
    sample_logs = [
        "081104 080000 325 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1600414767929239915 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
        "081104 080000 326 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1600414767929239916 src: /10.250.19.103:54107 dest: /10.250.19.103:50010",
        "081104 080000 327 WARN dfs.DataNode$DataXceiver: Failed to connect to /10.250.19.104:50010",
        "081104 080000 328 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/sort/input/part-00000. blk_-1600414767929239917",
        "081104 080000 329 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1600414767929239918 src: /10.250.19.105:54108 dest: /10.250.19.105:50010",
        "081104 080000 330 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.250.19.102:50010 is added to blk_-1600414767929239915 size 67108864",
        "081104 080000 331 WARN dfs.DataNode$DataXceiver: Failed to connect to /10.250.19.106:50010",
    ]
    
    # 创建 LILAC 解析器
    parser = LILACParser(use_llm=False, cache_enabled=True)
    
    # 执行离线阶段
    print("\n--- 离线阶段：采样并生成示范 ---")
    parser.offline_phase(sample_logs)
    print(f"采样数量: {len(parser.demonstrations)}")
    print(f"示范示例:")
    for demo in parser.demonstrations[:3]:
        print(f"  日志: {demo['log'][:60]}...")
        print(f"  模板: {demo['template']}")
    
    # 在线解析
    print("\n--- 在线阶段：解析日志 ---")
    for log in sample_logs:
        template = parser.parse(log)
        print(f"日志: {log[:80]}...")
        print(f"模板: {template}")
        print("-" * 60)
    
    # 输出统计信息
    print("\n--- 统计信息 ---")
    stats = parser.get_stats()
    print(f"总日志数: {stats['total_log_count']}")
    print(f"总聚类数: {stats['total_cluster_count']}")
    print(f"LLM 调用次数: {stats['llm_call_count']}")
    if 'cache_stats' in stats:
        cache = stats['cache_stats']
        print(f"缓存命中率: {cache['hit_rate']:.2%}")
        print(f"缓存大小: {cache['cache_size']}")
