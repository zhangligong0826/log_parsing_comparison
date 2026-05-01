# -*- coding: utf-8 -*-
"""
日志解析算法对比研究项目
========================

本项目实现了三种主流日志解析算法，并在 Loghub 数据集上进行系统评测：
1. Drain (ICWS 2017) - 基于固定深度树的在线日志解析
2. LogPPT - 基于预训练 Transformer 的日志解析
3. LILAC (FSE 2024) - 基于 LLM + 自适应解析缓存的日志解析

项目结构：
    log_parsing_comparison/
    ├── parsers/             # 三种算法的实现
    │   ├── __init__.py
    │   ├── drain.py         # Drain 算法
    │   ├── logppt.py        # LogPPT 算法
    │   └── lilac.py         # LILAC 算法
    ├── datasets/            # 数据集管理
    │   ├── __init__.py
    │   └── downloader.py    # Loghub 数据集下载与预处理
    ├── evaluation/          # 评测框架
    │   ├── __init__.py
    │   └── metrics.py       # 评测指标计算
    ├── utils/               # 工具函数
    │   ├── __init__.py
    │   └── preprocess.py    # 日志预处理工具
    ├── results/             # 评测结果输出
    ├── assets/              # 图片等资源
    ├── run_evaluation.py    # 主评测入口
    └── README.md            # 项目说明

作者：智能运维方向研究生
日期：2026-05-01
"""

__version__ = "1.0.0"
__author__ = "智能运维研究"
