# -*- coding: utf-8 -*-
"""
Pytest 配置文件
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

collect_ignore = ["setup.py"]
