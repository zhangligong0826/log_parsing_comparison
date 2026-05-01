# -*- coding: utf-8 -*-
"""
Drain 日志解析算法实现
=======================

论文: "Drain: An Online Log Parsing Approach with Fixed Depth Tree"
作者: Pinjia He, Jieming Zhu, Zibin Zheng, Michael R. Lyu
会议: ICWS 2017
代码参考: https://github.com/logpai/logparser

算法核心思想：
    Drain 使用一棵固定深度的前缀树（Prefix Tree）来组织和索引日志模板。
    树的结构为三层：
    - 第1层（根节点层）：按日志 token 数量分组
    - 第2层（固定深度层）：按前几个 token 的位置分组
    - 第3层（叶子节点层）：存储具体的日志组（Log Group）

    对于每条新日志，Drain 按以下步骤处理：
    1. 根据日志 token 数量定位到第1层节点
    2. 根据前几个 token 定位到第2层节点
    3. 在第3层的日志组中搜索最相似的模板
    4. 如果找到相似度足够高的模板，则归入该组；否则创建新组

    相似度计算使用序列匹配（sequence matching），
    通过计算 token 级别的相似度来衡量日志与模板的匹配程度。

Drain 的优势：
    - 在线处理，无需多次遍历
    - 时间复杂度接近 O(n)，处理速度快
    - 对结构化程度较高的日志效果很好

Drain 的局限：
    - 依赖手工设计的相似度函数
    - 对复杂日志格式的适应性有限
    - 参数（如深度、相似度阈值）需要调优

与 LogPPT 的关系：
    LogPPT 用预训练 Transformer 替代了 Drain 的手工相似度函数，
    通过模型自动学习 token 之间的关系。

与 LILAC 的关系：
    LILAC 用 LLM 替代了 Drain 的整个解析框架，
    通过少样本学习（ICL）实现更智能的解析。
"""

import re
from collections import defaultdict
from typing import List, Dict, Optional, Tuple

from ..utils.preprocess import is_variable
from ..utils.config import PROJECT_ROOT
from .base import BaseParser


class LogCluster:
    """
    日志聚类（Log Cluster）类。
    
    每个 LogCluster 代表一组具有相同模板的日志消息。
    它存储了：
    - 模板（template）：日志的固定部分，变量用 <*> 占位
    - 日志数量（log_count）：属于该组的日志条数
    - token 大小（size）：模板中 token 的数量
    
    属性:
        template (List[str]): 日志模板，例如 ['Receiving', 'block', '<*>', 'from', '<*>']
        log_count (int): 该聚类中包含的日志数量
        size (int): 模板的 token 数量
    """
    
    def __init__(self, template: List[str], log_count: int = 1):
        """
        初始化日志聚类。
        
        参数:
            template (List[str]): 日志模板 token 列表
            log_count (int): 初始日志数量，默认为 1
        """
        self.template = template    # 日志模板
        self.log_count = log_count  # 该聚类中的日志数量
        self.size = len(template)   # 模板的 token 数量
    
    def get_template(self) -> str:
        """
        获取模板的字符串表示。
        
        返回:
            str: 用空格连接的模板字符串
        """
        return ' '.join(self.template)


class DrainParser(BaseParser):
    """
    Drain 日志解析器。

    Drain 是一种高效的在线日志解析算法，使用固定深度的前缀树结构
    来组织和索引日志模板。其核心优势在于处理速度快、无需多次遍历。

    参数:
        depth (int): 前缀树第2层的深度，即用于索引的 token 数量。
                     默认为 4，表示使用前4个 token 进行分组。
                     增大 depth 可以提高精度但降低速度。
        max_children (int): 每个第2层节点的最大子节点数。
                           当超过此数量时，最不活跃的节点会被移除。
                           默认为 100。
        max_clusters (int): 每个叶子节点中最大日志组数。
                          默认为 100。
        sim_threshold (float): 相似度阈值，范围 [0, 1]。
                             当日志与模板的相似度超过此阈值时，
                             认为匹配成功。默认为 0.5。

    使用示例:
        >>> parser = DrainParser(depth=4, sim_threshold=0.5)
        >>> parser.parse("Block blk_-1600414767929239915")
        >>> parser.parse("Block blk_-1600414767929239916")
        >>> print(parser.get_clusters())
    """

    def __init__(
        self,
        depth: int = 4,
        max_children: int = 100,
        max_clusters: int = 100,
        sim_threshold: float = 0.5
    ):
        """
        初始化 Drain 解析器。

        参数:
            depth (int): 前缀树第2层深度
            max_children (int): 最大子节点数
            max_clusters (int): 最大聚类数
            sim_threshold (float): 相似度阈值
        """
        super().__init__(name="Drain", version="1.0")
        self.depth = depth                  # 前缀树深度
        self.max_children = max_children    # 最大子节点数
        self.max_clusters = max_clusters    # 最大聚类数
        self.sim_threshold = sim_threshold  # 相似度阈值

        # ============================================================
        # 核心数据结构：固定深度的前缀树
        # ============================================================
        # 第1层：按日志 token 数量分组
        # 结构: {token_count: {prefix_key: [LogCluster, ...]}}
        #
        # 例如:
        # {
        #     5: {  # token 数量为 5 的日志
        #         ("Receiving", "block", "<*>", "from"): [LogCluster1, LogCluster2],
        #         ("Connection", "from", "<*>", "refused"): [LogCluster3]
        #     }
        # }
        self.root_node: Dict[int, Dict[tuple, List[LogCluster]]] = defaultdict(
            lambda: defaultdict(list)
        )

        self._total_log_count = 0
        self.total_cluster_count = 0
    
    def _get_token_count_key(self, token_count: int) -> int:
        """
        获取第1层索引的 key。
        
        Drain 将日志按 token 数量分组。为了处理 token 数量相近的日志，
        可以将相近的数量映射到同一个 key（本实现使用精确匹配）。
        
        参数:
            token_count (int): 日志的 token 数量
        
        返回:
            int: 第1层的索引 key
        """
        return token_count
    
    def _get_prefix_key(self, tokens: List[str]) -> tuple:
        """
        获取第2层索引的 key（前缀）。
        
        使用日志前 depth 个 token 作为前缀 key。
        对于变量 token（包含数字的），使用通配符 <*> 替代，
        这样具有相同结构的日志会被分到同一组。
        
        参数:
            tokens (List[str]): 日志的 token 列表
        
        返回:
            tuple: 前缀 key，例如 ("Receiving", "block", "<*>", "from")
        
        示例:
            >>> self._get_prefix_key(["Receiving", "block", "blk_123", "from"])
            ('Receiving', 'block', '<*>', 'from')
        """
        prefix_key = []
        for i in range(min(self.depth, len(tokens))):
            # 如果 token 是变量（包含数字），则用通配符替代
            if is_variable(tokens[i]):
                prefix_key.append('<*>')
            else:
                prefix_key.append(tokens[i])
        return tuple(prefix_key)
    
    def _sequence_match(
        self,
        template: List[str],
        tokens: List[str]
    ) -> Tuple[float, List[str]]:
        """
        序列匹配算法：计算日志与模板的相似度。
        
        这是 Drain 算法的核心步骤之一。对于给定的日志 token 序列和模板，
        逐 token 比较并计算相似度。
        
        匹配规则：
        1. 如果模板中对应位置是 <*>（通配符），则认为匹配
        2. 如果两个 token 完全相同，则认为匹配
        3. 如果两个 token 都包含数字，则认为匹配（都是变量）
        4. 否则不匹配
        
        同时，根据匹配结果更新模板：
        - 如果原来相同的 token 变成了不同，则更新为 <*>
        
        参数:
            template (List[str]): 已有的日志模板
            tokens (List[str]): 当前日志的 token 列表
        
        返回:
            Tuple[float, List[str]]: 
                - sim (float): 相似度得分，范围 [0, 1]
                - new_template (List[str]): 更新后的模板
    
        示例:
            >>> template = ['Block', 'blk_<*>', 'from', '<*>']
            >>> tokens = ['Block', 'blk_12345', 'from', 'src']
            >>> sim, new_tpl = self._sequence_match(template, tokens)
            >>> sim  # 应该为 1.0（完全匹配）
            1.0
        """
        assert len(template) == len(tokens), \
            f"模板长度({len(template)})与 token 长度({len(tokens)})不匹配"
        
        match_count = 0  # 匹配的 token 数量
        new_template = []  # 更新后的模板
        
        for i in range(len(template)):
            tpl_token = template[i]
            log_token = tokens[i]
            
            # 情况1: 模板中已经是通配符，直接匹配
            if tpl_token == '<*>':
                match_count += 1
                new_template.append('<*>')
            
            # 情况2: 两个 token 完全相同
            elif tpl_token == log_token:
                match_count += 1
                new_template.append(tpl_token)
            
            # 情况3: 两个 token 都包含数字（都是变量），更新为通配符
            elif is_variable(tpl_token) and is_variable(log_token):
                match_count += 1
                new_template.append('<*>')
            
            # 情况4: 不匹配，更新为通配符
            else:
                new_template.append('<*>')
        
        # 计算相似度 = 匹配数 / 总数
        sim = match_count / len(tokens) if tokens else 0
        return sim, new_template
    
    def _find_best_match(
        self,
        tokens: List[str],
        cluster_list: List[LogCluster]
    ) -> Tuple[Optional[LogCluster], List[str]]:
        """
        在日志组列表中找到与当前日志最匹配的聚类。
        
        遍历所有聚类，计算当前日志与每个聚类模板的相似度，
        返回相似度最高且超过阈值的聚类。
        
        注意：这里使用加权相似度，即同时考虑模板相似度和聚类大小。
        较大的聚类（包含更多日志）会被优先匹配，这体现了 Drain 的
        "频繁优先"思想——更常见的模板更有可能是正确的。
        
        参数:
            tokens (List[str]): 当前日志的 token 列表
            cluster_list (List[LogCluster]): 候选聚类列表
        
        返回:
            Tuple[Optional[LogCluster], List[str]]:
                - best_cluster: 最佳匹配的聚类，如果没有超过阈值的则返回 None
                - new_template: 更新后的模板
        """
        import math
        search_clusters = sorted(
            [c for c in cluster_list if c.size == len(tokens)],
            key=lambda x: x.log_count,
            reverse=True
        )[:self.max_clusters]

        best_cluster = None
        best_sim = -1
        best_template = None

        for cluster in search_clusters:
            sim, new_template = self._sequence_match(cluster.template, tokens)

            weighted_sim = sim * (1 + math.log(cluster.log_count + 1))

            if weighted_sim > best_sim:
                best_sim = weighted_sim
                best_cluster = cluster
                best_template = new_template

                if sim == 1.0:
                    return best_cluster, best_template

        if best_sim >= self.sim_threshold:
            return best_cluster, best_template

        return None, tokens
    
    def _add_cluster(self, prefix_key: tuple, cluster: LogCluster, token_count: int):
        """
        将新的日志聚类添加到前缀树中。
        
        如果该前缀 key 下的聚类数量超过 max_clusters，
        则移除日志数量最少的聚类（LRU 策略）。
        
        参数:
            prefix_key (tuple): 第2层的前缀 key
            cluster (LogCluster): 要添加的聚类
            token_count (int): token 数量
        """
        cluster_list = self.root_node[token_count][prefix_key]
        cluster_list.append(cluster)
        
        # 如果聚类数量超过上限，移除最不活跃的
        if len(cluster_list) > self.max_clusters:
            # 按日志数量排序，移除最少的
            cluster_list.sort(key=lambda x: x.log_count)
            cluster_list.pop(0)
    
    def parse(self, log_content: str) -> str:
        """
        解析单条日志消息。
        
        这是 Drain 解析器的核心方法，实现了完整的解析流程：
        
        步骤1: 分词 - 将日志内容分割为 token 列表
        步骤2: 第1层索引 - 根据 token 数量定位
        步骤3: 第2层索引 - 根据前缀 key 定位
        步骤4: 搜索匹配 - 在候选聚类中找最佳匹配
        步骤5: 更新/创建 - 更新已有聚类或创建新聚类
        
        参数:
            log_content (str): 日志内容（已去除时间戳等前缀）
        
        返回:
            str: 匹配到的日志模板字符串
        
        示例:
            >>> parser = DrainParser()
            >>> result = parser.parse("Block blk_-1600414767929239915 from src")
            >>> print(result)
            'Block <*> from <*>'
        """
        # 步骤1: 分词
        content = log_content.strip()
        if not content:
            return ''
        
        tokens = content.split()
        if not tokens:
            return ''
        
        token_count = len(tokens)
        
        # 步骤2: 第1层索引 - 按 token 数量定位
        count_key = self._get_token_count_key(token_count)
        
        # 步骤3: 第2层索引 - 按前缀 key 定位
        prefix_key = self._get_prefix_key(tokens)
        
        # 步骤4: 在候选聚类中搜索最佳匹配
        cluster_list = self.root_node[count_key][prefix_key]
        best_cluster, new_template = self._find_best_match(tokens, cluster_list)
        
        # 步骤5: 更新或创建聚类
        if best_cluster is not None:
            # 找到匹配的聚类，更新模板和计数
            best_cluster.template = new_template
            best_cluster.log_count += 1
        else:
            # 没有匹配的聚类，创建新的
            # 将变量 token 替换为 <*>
            template = []
            for token in tokens:
                if is_variable(token):
                    template.append('<*>')
                else:
                    template.append(token)
            
            new_cluster = LogCluster(template, log_count=1)
            self._add_cluster(prefix_key, new_cluster, count_key)
            self.total_cluster_count += 1
        
        self._total_log_count += 1
        
        # 返回匹配到的模板
        if best_cluster is not None:
            return best_cluster.get_template()
        else:
            return ' '.join(new_template)
    
    def parse_batch(self, log_lines: List[str]) -> Dict[str, List[str]]:
        """
        批量解析日志消息。
        
        参数:
            log_lines (List[str]): 日志行列表
        
        返回:
            Dict[str, List[str]]: 包含以下键的字典：
                - 'templates': 每条日志对应的模板列表
                - 'cluster_count': 最终的聚类数量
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
            List[Dict]: 聚类列表，每个聚类包含：
                - template: 模板字符串
                - log_count: 日志数量
                - size: token 数量
        """
        clusters = []
        for token_count, prefix_dict in self.root_node.items():
            for prefix_key, cluster_list in prefix_dict.items():
                for cluster in cluster_list:
                    clusters.append({
                        'template': cluster.get_template(),
                        'log_count': cluster.log_count,
                        'size': cluster.size
                    })
        
        # 按日志数量降序排序
        clusters.sort(key=lambda x: x['log_count'], reverse=True)
        return clusters
    
    def get_stats(self) -> Dict:
        """
        获取解析器的统计信息。
        
        返回:
            Dict: 包含以下统计信息：
                - total_log_count: 处理的总日志数
                - total_cluster_count: 创建的总聚类数
        """
        return {
            'total_log_count': self.total_log_count,
            'total_cluster_count': self.total_cluster_count
        }


def load_log_file(file_path: str, regex: str = None) -> List[str]:
    """
    从文件加载日志数据。
    
    参数:
        file_path (str): 日志文件路径
        regex (str): 可选的正则表达式，用于从每行中提取日志内容部分。
                    如果为 None，则使用整行作为日志内容。
    
    返回:
        List[str]: 日志内容列表
    """
    log_messages = []
    
    # 默认正则：提取日志内容（跳过时间戳等前缀）
    if regex is None:
        regex = r'([\w.-]+)\s+([\w.-]+)\s+\[?(\d{2}:\d{2}:\d{2})?\]?\s*(.*)'
    
    pattern = re.compile(regex)
    
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # 尝试匹配正则
            match = pattern.search(line)
            if match and len(match.groups()) >= 4:
                content = match.group(4).strip()
                if content:
                    log_messages.append(content)
            else:
                # 如果正则不匹配，使用整行
                log_messages.append(line)
    
    return log_messages


if __name__ == '__main__':
    # ============================================================
    # 演示：使用 Drain 解析 HDFS 日志
    # ============================================================
    print("=" * 60)
    print("Drain 日志解析算法演示")
    print("=" * 60)
    
    # 示例日志数据（模拟 HDFS 日志格式）
    sample_logs = [
        "081104 080000 325 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1600414767929239915 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
        "081104 080000 326 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1600414767929239916 src: /10.250.19.103:54107 dest: /10.250.19.103:50010",
        "081104 080000 327 WARN dfs.DataNode$DataXceiver: Failed to connect to /10.250.19.104:50010",
        "081104 080000 328 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/sort/input/part-00000. blk_-1600414767929239917",
        "081104 080000 329 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1600414767929239918 src: /10.250.19.105:54108 dest: /10.250.19.105:50010",
        "081104 080000 330 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.250.19.102:50010 is added to blk_-1600414767929239915 size 67108864",
        "081104 080000 331 WARN dfs.DataNode$DataXceiver: Failed to connect to /10.250.19.106:50010",
    ]
    
    # 创建 Drain 解析器
    parser = DrainParser(depth=4, sim_threshold=0.5)
    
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
