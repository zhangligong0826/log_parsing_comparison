# -*- coding: utf-8 -*-
"""
数据集模块初始化
"""
from .downloader import (
    DATASET_CONFIGS,
    DATASET_DIR,
    download_dataset,
    download_all_datasets,
    load_dataset,
    get_dataset_list
)

__all__ = [
    'DATASET_CONFIGS',
    'DATASET_DIR',
    'download_dataset',
    'download_all_datasets',
    'load_dataset',
    'get_dataset_list'
]
