# -*- coding: utf-8 -*-
"""
Pytest entrypoints for the project tests.

The original tests live in ``tests/__init__.py`` so they can still be run as a
small script. Importing them here makes normal pytest discovery work.
"""

import csv
import zipfile

import pytest

from log_parsing_comparison.datasets.downloader import (
    _create_synthetic_dataset,
    _find_log_file,
    _load_structured_labels,
    _safe_extract_zip,
)

from . import (
    test_base_parser_interface,
    test_compute_group_accuracy,
    test_config,
    test_detect_log_format,
    test_drain_parser,
    test_has_numbers,
    test_is_variable,
    test_kn_cache,
    test_lilac_parser,
    test_logppt_parser,
    test_normalize_template,
    test_parsers_consistency,
    test_preprocess_log_line,
    test_tokenize,
    test_wildcard_tokens,
)


def test_safe_extract_zip_rejects_path_traversal(tmp_path):
    """压缩包里如果有 ../ 路径，安全解压函数必须拒绝。"""
    archive_path = tmp_path / 'bad.zip'
    target_dir = tmp_path / 'target'
    target_dir.mkdir()

    with zipfile.ZipFile(archive_path, 'w') as zf:
        zf.writestr('../evil.txt', 'should not be extracted')

    with zipfile.ZipFile(archive_path, 'r') as zf:
        with pytest.raises(ValueError):
            _safe_extract_zip(zf, str(target_dir))


def test_find_log_file_ignores_template_csv(tmp_path):
    """搜索日志文件时，不能把 templates.csv 误当成日志。"""
    dataset_dir = tmp_path / 'dataset'
    nested_dir = dataset_dir / 'nested'
    nested_dir.mkdir(parents=True)
    (dataset_dir / 'BGL_templates.csv').write_text('EventId,Template\n', encoding='utf-8')
    log_file = nested_dir / 'BGL.log'
    log_file.write_text('real log line\n', encoding='utf-8')

    found = _find_log_file(str(dataset_dir), {'name': 'BGL', 'log_file': 'BGL.log'})
    assert found == str(log_file)


def test_synthetic_spark_replaces_task_id(tmp_path):
    """Spark 合成数据不能残留 {task_id} 这种未替换占位符。"""
    dataset_dir = tmp_path / 'Spark'
    _create_synthetic_dataset('Spark', str(dataset_dir))

    log_text = (dataset_dir / 'Spark.log').read_text(encoding='utf-8')
    assert '{task_id}' not in log_text
    assert 'synthetic-fallback' in (dataset_dir / '_DATA_ORIGIN.txt').read_text(encoding='utf-8')


def test_load_structured_labels_reads_per_line_labels(tmp_path):
    """structured 文件有逐行 EventId 时，才能用于真实 GA/TA 计算。"""
    structured_path = tmp_path / 'demo.log_structured.csv'
    with open(structured_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['LineId', 'EventId', 'EventTemplate'])
        writer.writeheader()
        writer.writerow({'LineId': 1, 'EventId': 'E1', 'EventTemplate': 'A <*>'})
        writer.writerow({'LineId': 2, 'EventId': 'E2', 'EventTemplate': 'B <*>'})

    labels, templates = _load_structured_labels(str(structured_path), expected_count=2)
    assert labels == ['E1', 'E2']
    assert templates == ['A <*>', 'B <*>']

    labels, templates = _load_structured_labels(str(structured_path), expected_count=3)
    assert labels is None
    assert templates is None
