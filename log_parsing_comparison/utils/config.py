# -*- coding: utf-8 -*-
"""
项目配置模块
============

统一管理项目路径和配置，避免硬编码路径。
"""

import os
from pathlib import Path


def get_project_root() -> Path:
    """
    获取项目根目录。

    项目根目录定义为 log_parsing_comparison 的父目录。

    返回:
        Path: 项目根目录的 Path 对象
    """
    return Path(__file__).resolve().parent.parent.parent


def get_project_root_str() -> str:
    """
    获取项目根目录的字符串路径。

    返回:
        str: 项目根目录的字符串路径
    """
    return str(get_project_root())


def ensure_dirs():
    """
    确保项目所需目录存在。
    """
    root = get_project_root()
    results_dir = root / 'log_parsing_comparison' / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)

    data_dir = root / 'log_parsing_comparison' / 'datasets' / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)


PROJECT_ROOT = get_project_root_str()
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'log_parsing_comparison', 'results')
DATASET_DIR = os.path.join(PROJECT_ROOT, 'log_parsing_comparison', 'datasets', 'data')

ensure_dirs()


if __name__ == '__main__':
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Results Dir: {RESULTS_DIR}")
    print(f"Dataset Dir: {DATASET_DIR}")
