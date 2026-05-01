# -*- coding: utf-8 -*-
"""
日志解析评测指标模块
======================

本模块实现了日志解析的标准评测指标，用于衡量解析算法的质量。

评测指标说明：
    1. Group Accuracy (分组准确率, GA)
       - 衡量解析器将日志正确分组的能力
       - 定义: 正确分组的日志数 / 总日志数
       - 是最常用的日志解析评测指标
    
    2. Template Accuracy (模板准确率, TA)
       - 衡量解析器生成的模板与标注模板的匹配程度
       - 定义: 模板完全匹配的日志数 / 总日志数
       - 比 GA 更严格，要求模板完全一致
    
    3. Parsing Accuracy (解析准确率, PA)
       - 综合考虑分组和模板的准确率
       - 定义: (GA + TA) / 2
    
    4. F1 Measure (F1 分数)
       - 基于精确率和召回率的综合指标
    
    5. 聚类统计
       - 聚类数量: 解析器发现的模板数量
       - 覆盖率: 被正确解析的日志比例

参考论文:
    - "Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics" (ISSRE 2023)
    - "A Large-scale Evaluation for Log Parsing Techniques: How Far are We?" (ISSTA 2024)
"""

import re
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

from ..utils.config import PROJECT_ROOT


WILDCARD_TOKENS = frozenset({'<*>', '<IP>', '<ID>', '<NUM>', '<PATH>'})


def _tokenize_template(template: str) -> Tuple[str]:
    """
    将模板转换为标准化的 token 序列。

    标准化规则：
    1. 按空格分割
    2. 将所有变量标记统一为 <*>
    3. 去除空 token

    参数:
        template (str): 日志模板字符串

    返回:
        Tuple[str]: 标准化的 token 元组

    示例:
        >>> _tokenize_template("Block <*> from <*>")
        ('Block', '<*>', 'from', '<*>')
        >>> _tokenize_template("Block <IP> from <ID>")
        ('Block', '<*>', 'from', '<*>')
    """
    tokens = template.strip().split()
    normalized = []

    for token in tokens:
        if token in WILDCARD_TOKENS:
            normalized.append('<*>')
        else:
            normalized.append(token)

    return tuple(normalized)


def _log_to_template_tuple(log_content: str) -> Tuple[str]:
    """
    将日志内容转换为模板元组（用于与标注模板对比）。
    
    参数:
        log_content (str): 日志内容
    
    返回:
        Tuple[str]: 模板元组
    """
    tokens = log_content.strip().split()
    return tuple(tokens)


def compute_group_accuracy(
    parsed_templates: List[str],
    ground_truth_labels: List[str]
) -> Dict:
    """
    计算分组准确率 (Group Accuracy, GA)。
    
    分组准确率衡量解析器是否将相同模板的日志分到了同一组。
    即使模板的具体内容不同，只要分组正确就算正确。
    
    计算方法：
    1. 分别按解析模板和标注标签建立日志索引集合
    2. 只有当某个标注组与某个解析组完全相同，才认为该组正确

    这种严格定义会同时惩罚拆分错误和合并错误。比如两个真实模板都被
    解析成同一个模板时，不能再被错误计为 100% 准确。
    
    参数:
        parsed_templates (List[str]): 解析器输出的模板列表
        ground_truth_labels (List[str]): 标注的模板标签列表
    
    返回:
        Dict: 包含 accuracy, correct_count, total_count
    """
    if not parsed_templates or not ground_truth_labels:
        return {'accuracy': 0.0, 'correct_count': 0, 'total_count': 0}
    
    assert len(parsed_templates) == len(ground_truth_labels), \
        f"模板数量({len(parsed_templates)})与标签数量({len(ground_truth_labels)})不匹配"
    
    total = len(parsed_templates)

    parsed_groups = defaultdict(set)
    for i, parsed_template in enumerate(parsed_templates):
        parsed_groups[parsed_template].add(i)

    gt_groups = defaultdict(set)
    for i, gt_label in enumerate(ground_truth_labels):
        gt_groups[gt_label].add(i)

    parsed_group_sets = set(frozenset(indices) for indices in parsed_groups.values())
    correct = sum(
        len(indices)
        for indices in gt_groups.values()
        if frozenset(indices) in parsed_group_sets
    )
    
    accuracy = correct / total if total > 0 else 0.0
    
    return {
        'accuracy': accuracy,
        'correct_count': correct,
        'total_count': total
    }


def compute_template_accuracy(
    parsed_templates: List[str],
    ground_truth_templates: List[str]
) -> Dict:
    """
    计算模板准确率 (Template Accuracy, TA)。
    
    模板准确率衡量解析器生成的模板与标注模板的精确匹配程度。
    这是最严格的评测指标。
    
    参数:
        parsed_templates (List[str]): 解析器输出的模板列表
        ground_truth_templates (List[str]): 标注的模板列表
    
    返回:
        Dict: 包含 accuracy, correct_count, total_count
    """
    if not parsed_templates or not ground_truth_templates:
        return {'accuracy': 0.0, 'correct_count': 0, 'total_count': 0}
    
    assert len(parsed_templates) == len(ground_truth_templates), \
        f"模板数量({len(parsed_templates)})与标注数量({len(ground_truth_templates)})不匹配"
    
    total = len(parsed_templates)
    correct = 0
    
    for parsed, gt in zip(parsed_templates, ground_truth_templates):
        parsed_tuple = _tokenize_template(parsed)
        gt_tuple = _tokenize_template(gt)
        
        if parsed_tuple == gt_tuple:
            correct += 1
    
    accuracy = correct / total if total > 0 else 0.0
    
    return {
        'accuracy': accuracy,
        'correct_count': correct,
        'total_count': total
    }


def compute_precision_recall_f1(
    parsed_templates: List[str],
    ground_truth_labels: List[str]
) -> Dict:
    """
    计算精确率、召回率和 F1 分数。
    
    将日志解析视为聚类问题，使用聚类评测指标：
    - Precision: 在解析器的同一组中，有多少确实属于同一标注组
    - Recall: 在标注的同一组中，有多少被解析器分到了同一组
    
    参数:
        parsed_templates (List[str]): 解析器输出的模板列表
        ground_truth_labels (List[str]): 标注的标签列表
    
    返回:
        Dict: 包含 precision, recall, f1
    """
    if not parsed_templates or not ground_truth_labels:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    
    total = len(parsed_templates)
    
    # 构建配对关系
    parsed_pairs = 0  # 解析器认为同一组的配对数
    gt_pairs = 0      # 标注中同一组的配对数
    correct_pairs = 0 # 两者一致的配对数
    
    for i in range(total):
        for j in range(i + 1, total):
            same_parsed = parsed_templates[i] == parsed_templates[j]
            same_gt = ground_truth_labels[i] == ground_truth_labels[j]
            
            if same_parsed:
                parsed_pairs += 1
            if same_gt:
                gt_pairs += 1
            if same_parsed and same_gt:
                correct_pairs += 1
    
    precision = correct_pairs / parsed_pairs if parsed_pairs > 0 else 0.0
    recall = correct_pairs / gt_pairs if gt_pairs > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def evaluate_parser(
    parsed_templates: List[str],
    ground_truth_labels: List[str],
    ground_truth_templates: Optional[List[str]] = None,
    parser_name: str = "Parser"
) -> Dict:
    """
    综合评测解析器的性能。
    
    参数:
        parsed_templates (List[str]): 解析器输出的模板列表
        ground_truth_labels (List[str]): 标注的标签列表（用于分组准确率）
        ground_truth_templates (List[str]): 标注的模板列表（用于模板准确率，可选）
        parser_name (str): 解析器名称
    
    返回:
        Dict: 综合评测结果
    """
    results = {
        'parser_name': parser_name,
        'total_logs': len(parsed_templates),
        'unique_templates': len(set(parsed_templates)),
    }
    
    # 计算分组准确率
    ga = compute_group_accuracy(parsed_templates, ground_truth_labels)
    results['group_accuracy'] = ga['accuracy']
    results['group_correct'] = ga['correct_count']
    
    # 计算模板准确率（如果有标注模板）
    if ground_truth_templates:
        ta = compute_template_accuracy(parsed_templates, ground_truth_templates)
        results['template_accuracy'] = ta['accuracy']
        results['template_correct'] = ta['correct_count']
        results['parsing_accuracy'] = (ga['accuracy'] + ta['accuracy']) / 2
    else:
        results['template_accuracy'] = None
        results['parsing_accuracy'] = ga['accuracy']
    
    # 计算 F1 分数（对较小的数据集）
    if len(parsed_templates) <= 2000:
        prf = compute_precision_recall_f1(parsed_templates, ground_truth_labels)
        results['precision'] = prf['precision']
        results['recall'] = prf['recall']
        results['f1'] = prf['f1']
    else:
        results['precision'] = None
        results['recall'] = None
        results['f1'] = None
    
    return results


def generate_ground_truth_from_templates(
    log_lines: List[str],
    template_mapping: Dict[str, str]
) -> Tuple[List[str], List[str]]:
    """
    从模板映射生成标注数据。
    
    当数据集没有逐条标注时，可以使用模板映射来生成标注。
    模板映射定义了日志内容模式到模板的对应关系。
    
    参数:
        log_lines (List[str]): 日志内容列表
        template_mapping (Dict[str, str]): 模式到模板的映射
    
    返回:
        Tuple[List[str], List[str]]: (标签列表, 模板列表)
    """
    labels = []
    templates = []
    
    for line in log_lines:
        matched = False
        for pattern, template in template_mapping.items():
            if re.search(pattern, line):
                labels.append(template)
                templates.append(template)
                matched = True
                break
        
        if not matched:
            # 未匹配的日志使用自身作为标签
            labels.append(line)
            templates.append(line)
    
    return labels, templates


if __name__ == '__main__':
    print("=" * 60)
    print("评测指标模块演示")
    print("=" * 60)
    
    # 模拟评测数据
    parsed = [
        'Block <*> from <*>',
        'Block <*> from <*>',
        'Block <*> from <*>',
        'Failed to connect to <*>',
        'Failed to connect to <*>',
        'Allocate block <*> for <*>',
    ]
    
    gt_labels = [
        'Block blk_* from *',
        'Block blk_* from *',
        'Block blk_* from *',
        'Failed to connect to *',
        'Failed to connect to *',
        'Allocate block * for *',
    ]
    
    # 计算分组准确率
    ga = compute_group_accuracy(parsed, gt_labels)
    print(f"\n分组准确率 (GA): {ga['accuracy']:.4f} ({ga['correct_count']}/{ga['total_count']})")
    
    # 计算模板准确率
    gt_templates = [
        'Block <*> from <*>',
        'Block <*> from <*>',
        'Block <*> from <*>',
        'Failed to connect to <*>',
        'Failed to connect to <*>',
        'Allocate <*> for <*>',
    ]
    ta = compute_template_accuracy(parsed, gt_templates)
    print(f"模板准确率 (TA): {ta['accuracy']:.4f} ({ta['correct_count']}/{ta['total_count']})")
    
    # 综合评测
    result = evaluate_parser(parsed, gt_labels, gt_templates, "DemoParser")
    print(f"\n综合评测结果:")
    for key, value in result.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
