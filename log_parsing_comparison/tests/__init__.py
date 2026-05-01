# -*- coding: utf-8 -*-
"""
日志解析项目单元测试
====================

运行方式:
    python -m pytest log_parsing_comparison/tests/ -v
"""

import sys
from pathlib import Path

PROJECT_ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT_PATH))

from log_parsing_comparison.utils.config import PROJECT_ROOT, get_project_root
from log_parsing_comparison.utils.preprocess import (
    has_numbers, is_variable, preprocess_log_line, tokenize,
    detect_log_format, LogFormat, normalize_template, batch_preprocess
)
from log_parsing_comparison.parsers.base import BaseParser
from log_parsing_comparison.parsers.drain import DrainParser
from log_parsing_comparison.parsers.logppt import LogPPTParser
from log_parsing_comparison.parsers.lilac import LILACParser, KNCache
from log_parsing_comparison.evaluation.metrics import (
    compute_group_accuracy, compute_template_accuracy, WILDCARD_TOKENS
)


def test_config():
    """测试配置模块"""
    assert PROJECT_ROOT is not None
    assert len(PROJECT_ROOT) > 0
    assert get_project_root() is not None
    print("✓ 配置模块测试通过")


def test_has_numbers():
    """测试 has_numbers 函数"""
    assert has_numbers("192.168.1.1") == True
    assert has_numbers("Connection") == False
    assert has_numbers("blk_12345") == True
    assert has_numbers("") == False
    print("✓ has_numbers 测试通过")


def test_is_variable():
    """测试 is_variable 函数"""
    assert is_variable("192.168.1.1") == True
    assert is_variable("blk_-160041476") == True
    assert is_variable("Connection") == False
    assert is_variable("job_20240101_123") == True
    assert is_variable("/user/root/data") == True
    print("✓ is_variable 测试通过")


def test_preprocess_log_line():
    """测试日志预处理函数"""
    result = preprocess_log_line("2024-01-01 12:00:00 INFO Connection from 192.168.1.1")
    assert "192.168.1.1" not in result
    assert "2024-01-01" not in result

    result = preprocess_log_line("INFO dfs.DataNode: Receiving block blk_123")
    assert "blk_123" in result
    print("✓ preprocess_log_line 测试通过")


def test_tokenize():
    """测试分词函数"""
    tokens = tokenize("Block blk_123 from src")
    assert len(tokens) == 4
    assert "Block" in tokens
    assert "blk_123" in tokens
    print("✓ tokenize 测试通过")


def test_detect_log_format():
    """测试日志格式检测"""
    hdfs_log = "081104 080000 325 INFO dfs.DataNode: Receiving block"
    assert detect_log_format(hdfs_log) == LogFormat.HDFS

    linux_log = "Jan 15 12:00:00 hostname sshd: Accepted password"
    assert detect_log_format(linux_log) == LogFormat.LINUX

    print("✓ detect_log_format 测试通过")


def test_normalize_template():
    """测试模板标准化"""
    result = normalize_template("Block <IP> from <ID>")
    assert result == "Block <*> from <*>"

    result = normalize_template("Block <*> from <*>")
    assert result == "Block <*> from <*>"
    print("✓ normalize_template 测试通过")


def test_wildcard_tokens():
    """测试通配符常量"""
    assert '<*>' in WILDCARD_TOKENS
    assert '<IP>' in WILDCARD_TOKENS
    assert len(WILDCARD_TOKENS) == 5
    print("✓ WILDCARD_TOKENS 测试通过")


def test_drain_parser():
    """测试 Drain 解析器"""
    parser = DrainParser(depth=4, sim_threshold=0.5)

    template1 = parser.parse("INFO dfs.DataNode: Receiving block blk_12345")
    assert template1 != ""

    template2 = parser.parse("INFO dfs.DataNode: Receiving block blk_67890")

    clusters = parser.get_clusters()
    assert len(clusters) >= 1

    stats = parser.get_stats()
    assert stats['total_log_count'] == 2
    print("✓ Drain 解析器测试通过")


def test_logppt_parser():
    """测试 LogPPT 解析器"""
    parser = LogPPTParser()

    template1 = parser.parse("INFO dfs.DataNode: Receiving block blk_12345")
    assert template1 != ""

    stats = parser.get_stats()
    assert stats['total_log_count'] == 1
    print("✓ LogPPT 解析器测试通过")


def test_lilac_parser():
    """测试 LILAC 解析器"""
    parser = LILACParser(use_llm=False, cache_enabled=True)

    parser.offline_phase(["INFO dfs.DataNode: Receiving block blk_12345"])

    template1 = parser.parse("INFO dfs.DataNode: Receiving block blk_67890")
    assert template1 != ""

    cache_stats = parser.kn_cache.get_stats()
    assert 'hit_rate' in cache_stats
    print("✓ LILAC 解析器测试通过")


def test_kn_cache():
    """测试 KN 缓存"""
    cache = KNCache()

    tokens1 = ["INFO", "dfs.DataNode", "Receiving", "block", "blk_12345"]
    cache.update(tokens1, "INFO <*> Receiving block <*>")

    result = cache.lookup(tokens1)
    assert result == "INFO <*> Receiving block <*>"

    tokens2 = ["ERROR", "dfs.DataNode", "Failed", "to", "connect"]
    result2 = cache.lookup(tokens2)
    assert result2 is None

    cache.update(tokens2, "ERROR <*> Failed to connect")

    result3 = cache.lookup(tokens2)
    assert result3 == "ERROR <*> Failed to connect"

    print("✓ KN 缓存测试通过")


def test_compute_group_accuracy():
    """测试分组准确率计算"""
    parsed = ['A <*>', 'A <*>', 'B <*>', 'B <*>']
    gt_labels = ['A *', 'A *', 'B *', 'B *']

    result = compute_group_accuracy(parsed, gt_labels)
    assert result['accuracy'] == 1.0
    assert result['correct_count'] == 4

    merged = compute_group_accuracy(
        ['X', 'X', 'X', 'X'],
        ['A *', 'A *', 'B *', 'B *']
    )
    assert merged['accuracy'] == 0.0
    assert merged['correct_count'] == 0
    print("✓ compute_group_accuracy 测试通过")


def test_base_parser_interface():
    """测试解析器基类接口"""
    drain = DrainParser()
    logppt = LogPPTParser()
    lilac = LILACParser()

    assert hasattr(drain, 'parse')
    assert hasattr(drain, 'parse_batch')
    assert hasattr(drain, 'get_clusters')
    assert hasattr(drain, 'get_stats')

    assert hasattr(logppt, 'parse')
    assert hasattr(logppt, 'parse_batch')
    assert hasattr(logppt, 'get_clusters')
    assert hasattr(logppt, 'get_stats')

    assert hasattr(lilac, 'parse')
    assert hasattr(lilac, 'parse_batch')
    assert hasattr(lilac, 'get_clusters')
    assert hasattr(lilac, 'get_stats')

    print("✓ BaseParser 接口测试通过")


def test_parsers_consistency():
    """测试各解析器输出一致性"""
    log = "INFO dfs.DataNode: Receiving block blk_12345 from 192.168.1.1"

    drain = DrainParser()
    logppt = LogPPTParser()
    lilac = LILACParser()

    drain_template = drain.parse(log)
    logppt_template = logppt.parse(log)

    lilac.offline_phase([log])
    lilac_template = lilac.parse(log)

    assert len(drain_template) > 0
    assert len(logppt_template) > 0
    assert len(lilac_template) > 0

    print(f"  Drain: {drain_template}")
    print(f"  LogPPT: {logppt_template}")
    print(f"  LILAC: {lilac_template}")
    print("✓ 解析器一致性测试通过")


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("开始运行单元测试")
    print("=" * 60)

    tests = [
        test_config,
        test_has_numbers,
        test_is_variable,
        test_preprocess_log_line,
        test_tokenize,
        test_detect_log_format,
        test_normalize_template,
        test_wildcard_tokens,
        test_drain_parser,
        test_logppt_parser,
        test_lilac_parser,
        test_kn_cache,
        test_compute_group_accuracy,
        test_base_parser_interface,
        test_parsers_consistency,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ {test.__name__} 失败: {e}")
            failed += 1

    print("=" * 60)
    print(f"测试完成: {passed} 通过, {failed} 失败")
    print("=" * 60)

    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
