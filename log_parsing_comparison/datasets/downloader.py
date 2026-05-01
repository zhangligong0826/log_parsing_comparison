# -*- coding: utf-8 -*-
"""
Loghub 数据集下载与预处理模块
================================

本模块负责从 Loghub (https://github.com/logpai/loghub) 下载和管理
日志数据集。Loghub 是日志解析领域最权威的基准数据集集合。

包含的数据集（共16个）：
    分布式系统:
        - HDFS_v1: Hadoop 分布式文件系统日志 (有标签)
        - HDFS_v2: Hadoop 分布式文件系统日志 (无标签)
        - HDFS_v3: Hadoop TraceBench 日志 (有标签)
        - Hadoop: Hadoop MapReduce 日志 (有标签)
        - Spark: Spark 任务日志 (无标签)
        - Zookeeper: ZooKeeper 服务日志 (无标签)
        - OpenStack: OpenStack 基础设施日志 (有标签)
    
    超级计算机:
        - BGL: Blue Gene/L 超级计算机日志 (有标签)
        - HPC: 高性能集群日志 (无标签)
        - Thunderbird: Thunderbird 超级计算机日志 (有标签)
    
    操作系统:
        - Windows: Windows 事件日志 (无标签)
        - Linux: Linux 系统日志 (无标签)
        - Mac: Mac OS 日志 (无标签)
    
    移动系统:
        - Android_v1: Android 框架日志 (无标签)
        - Android_v2: Android 框架日志 (无标签)
        - HealthApp: 健康应用日志 (无标签)
    
    服务器应用:
        - Apache: Apache Web 服务器错误日志 (无标签)
        - OpenSSH: OpenSSH 服务器日志 (无标签)
    
    独立软件:
        - Proxifier: Proxifier 软件日志 (无标签)

数据集格式：
    每个数据集目录包含:
    - log_file: 原始日志文件（.log 或 .csv）
    - templates.csv: 人工标注的日志模板（部分数据集有）
    - structured_templates.csv: 结构化模板（部分数据集有）
"""

import os
import re
import csv
import hashlib
import urllib.request
import zipfile
import tarfile
import sys
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from ..utils.config import DATASET_DIR

# 这个小文件用于记录数据来源。以后看到某个数据集结果时，可以知道它是
# 真正从 Loghub/Zenodo 解压来的，还是下载失败后自动生成的合成兜底数据。
DATA_ORIGIN_MARKER = '_DATA_ORIGIN.txt'


# ============================================================
# Loghub 数据集配置
# ============================================================
# 每个数据集的配置信息，包括：
# - name: 数据集名称
# - url: 下载地址（来自 Zenodo）
# - has_labels: 是否有标注的模板
# - log_file: 日志文件名（解压后）
# - template_file: 模板文件名（如果有）
# - description: 数据集描述
# - category: 数据集类别

DATASET_CONFIGS = {
    'HDFS': {
        'name': 'HDFS_v1',
        'url': 'https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1',
        'has_labels': True,
        'log_file': 'HDFS.log',
        'template_file': 'HDFS_templates.csv',
        'description': 'Hadoop分布式文件系统日志',
        'category': '分布式系统',
        'log_format': '<Date> <Time> <Pid> <Level> <Component>: <Content>',
        'regex': r'(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+):\s+(.*)',
        'content_group': 6,
    },
    'BGL': {
        'name': 'BGL',
        'url': 'https://zenodo.org/records/8196385/files/BGL.zip?download=1',
        'has_labels': True,
        'log_file': 'BGL.log',
        'template_file': 'BGL_templates.csv',
        'description': 'Blue Gene/L超级计算机日志',
        'category': '超级计算机',
        'log_format': '<Label> <Timestamp> <Date> <Node> <Repeat> <Type> <Level> <Component> <Content>',
        'regex': r'^-\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+\[(\S+)\]\s+(.*)$',
        'content_group': 9,
    },
    'OpenStack': {
        'name': 'OpenStack',
        'url': 'https://zenodo.org/records/8196385/files/OpenStack.tar.gz?download=1',
        'has_labels': True,
        'log_file': 'OpenStack.log',
        'template_file': 'OpenStack_templates.csv',
        'description': 'OpenStack基础设施日志',
        'category': '分布式系统',
        'log_format': '<Date> <Time> <Pid> <Level> <Component> [<REQ>] <Content>',
        'regex': r'(\S+)\s+(\S+)\s+(\d+)\s+(\S+)\s+(\S+)\s+\[.*?\]\s+(.*)',
        'content_group': 6,
    },
    'Thunderbird': {
        'name': 'Thunderbird',
        'url': 'https://zenodo.org/records/8196385/files/Thunderbird.tar.gz?download=1',
        'has_labels': True,
        'log_file': 'Thunderbird.log',
        'template_file': 'Thunderbird_templates.csv',
        'description': 'Thunderbird超级计算机日志',
        'category': '超级计算机',
        'log_format': '<Label> <Timestamp> <Date> <Node> <Repeat> <Type> <Level> <Component> <Content>',
        'regex': r'^-\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+\[(\S+)\]\s+(.*)$',
        'content_group': 9,
    },
    'Hadoop': {
        'name': 'Hadoop',
        'url': 'https://zenodo.org/records/8196385/files/Hadoop.zip?download=1',
        'has_labels': True,
        'log_file': 'Hadoop.log',
        'template_file': 'Hadoop_templates.csv',
        'description': 'Hadoop MapReduce日志',
        'category': '分布式系统',
        'log_format': '<Date> <Time> <Level> <Component>: <Content>',
        'regex': r'(\S+)\s+(\S+)\s+(\S+)\s+(\S+):\s+(.*)',
        'content_group': 5,
    },
    'Spark': {
        'name': 'Spark',
        'url': 'https://zenodo.org/records/8196385/files/Spark.tar.gz?download=1',
        'has_labels': False,
        'log_file': 'Spark.log',
        'template_file': None,
        'description': 'Spark任务日志',
        'category': '分布式系统',
        'log_format': '<Date> <Time> <Level> <Component>: <Content>',
        'regex': r'(\d{2}/\d{2}/\d{2})\s+(\d{2}:\d{2}:\d{2})\s+(\S+)\s+(\S+):\s+(.*)',
        'content_group': 5,
    },
    'Zookeeper': {
        'name': 'Zookeeper',
        'url': 'https://zenodo.org/records/8196385/files/Zookeeper.tar.gz?download=1',
        'has_labels': False,
        'log_file': 'Zookeeper.log',
        'template_file': None,
        'description': 'ZooKeeper服务日志',
        'category': '分布式系统',
        'log_format': '<Date> <Time> <Level> [Main-<Thread>] <Component>: <Content>',
        'regex': r'(\S+)\s+(\S+)\s+(\S+)\s+\[.*?\]\s+(\S+):\s+(.*)',
        'content_group': 5,
    },
    'HPC': {
        'name': 'HPC',
        'url': 'https://zenodo.org/records/8196385/files/HPC.zip?download=1',
        'has_labels': False,
        'log_file': 'HPC.log',
        'template_file': None,
        'description': '高性能集群日志',
        'category': '超级计算机',
        'log_format': '<Date> <Time> <Level> <Node> <Component>: <Content>',
        'regex': r'(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+):\s+(.*)',
        'content_group': 6,
    },
    'Linux': {
        'name': 'Linux',
        'url': 'https://zenodo.org/records/8196385/files/Linux.tar.gz?download=1',
        'has_labels': False,
        'log_file': 'Linux.log',
        'template_file': None,
        'description': 'Linux系统日志',
        'category': '操作系统',
        'log_format': '<Month> <Day> <Time> <Level> <Component>: <Content>',
        'regex': r'(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+):\s+(.*)',
        'content_group': 6,
    },
    'Mac': {
        'name': 'Mac',
        'url': 'https://zenodo.org/records/8196385/files/Mac.tar.gz?download=1',
        'has_labels': False,
        'log_file': 'Mac.log',
        'template_file': None,
        'description': 'Mac OS日志',
        'category': '操作系统',
        'log_format': '<Timestamp> <Level> <Component> <Content>',
        'regex': r'(\S+\s+\S+)\s+(\S+)\s+(\S+)\s+(.*)',
        'content_group': 4,
    },
    'Windows': {
        'name': 'Windows',
        'url': 'https://zenodo.org/records/8196385/files/Windows.tar.gz?download=1',
        'has_labels': False,
        'log_file': 'Windows.log',
        'template_file': None,
        'description': 'Windows事件日志',
        'category': '操作系统',
        'log_format': '<Date> <Time> <Level> <Component> <Content>',
        'regex': r'(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.*)',
        'content_group': 5,
    },
    'Android': {
        'name': 'Android_v1',
        'url': 'https://zenodo.org/records/8196385/files/Android_v1.zip?download=1',
        'has_labels': False,
        'log_file': 'Android.log',
        'template_file': None,
        'description': 'Android框架日志',
        'category': '移动系统',
        'log_format': '<Date> <Time> <Pid> <Tid> <Level> <Component>: <Content>',
        'regex': r'(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+):\s+(.*)',
        'content_group': 7,
    },
    'HealthApp': {
        'name': 'HealthApp',
        'url': 'https://zenodo.org/records/8196385/files/HealthApp.tar.gz?download=1',
        'has_labels': False,
        'log_file': 'HealthApp.log',
        'template_file': None,
        'description': '健康应用日志',
        'category': '移动系统',
        'log_format': '<Timestamp> <Component> <Level> <Content>',
        'regex': r'(\S+)\s+(\S+)\s+(\S+)\s+(.*)',
        'content_group': 4,
    },
    'Apache': {
        'name': 'Apache',
        'url': 'https://zenodo.org/records/8196385/files/Apache.tar.gz?download=1',
        'has_labels': False,
        'log_file': 'Apache.log',
        'template_file': None,
        'description': 'Apache Web服务器错误日志',
        'category': '服务器应用',
        'log_format': '<Day> <Month> <Time> <Level> <Component>: <Content>',
        'regex': r'(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+):\s+(.*)',
        'content_group': 6,
    },
    'OpenSSH': {
        'name': 'OpenSSH',
        'url': 'https://zenodo.org/records/8196385/files/SSH.tar.gz?download=1',
        'has_labels': False,
        'log_file': 'OpenSSH.log',
        'template_file': None,
        'description': 'OpenSSH服务器日志',
        'category': '服务器应用',
        'log_format': '<Date> <Time> <Level> <Component>: <Content>',
        'regex': r'(\S+)\s+(\S+)\s+(\S+)\s+(\S+):\s+(.*)',
        'content_group': 5,
    },
    'Proxifier': {
        'name': 'Proxifier',
        'url': 'https://zenodo.org/records/8196385/files/Proxifier.tar.gz?download=1',
        'has_labels': False,
        'log_file': 'Proxifier.log',
        'template_file': None,
        'description': 'Proxifier软件日志',
        'category': '独立软件',
        'log_format': '<Date> <Time> <Level> <Content>',
        'regex': r'(\S+)\s+(\S+)\s+(\S+)\s+(.*)',
        'content_group': 4,
    },
}


def _write_data_origin(dataset_dir: str, origin: str):
    """
    写入数据来源标记。

    对代码小白来说，可以把它理解成一个“便签”：告诉我们这个目录里的
    数据到底是下载解压来的，还是程序临时生成的合成数据。
    """
    os.makedirs(dataset_dir, exist_ok=True)
    marker_path = os.path.join(dataset_dir, DATA_ORIGIN_MARKER)
    with open(marker_path, 'w', encoding='utf-8') as f:
        f.write(origin)


def _read_data_origin(dataset_dir: str) -> str:
    """读取数据来源标记；老数据没有标记时，默认认为是本地已有数据。"""
    marker_path = os.path.join(dataset_dir, DATA_ORIGIN_MARKER)
    if not os.path.exists(marker_path):
        return 'existing-local'

    with open(marker_path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read().strip() or 'existing-local'


def _sha256_file(file_path: str) -> str:
    """
    计算文件 SHA256。

    现在配置里还没有官方 hash；这个函数先放好。以后只要在
    DATASET_CONFIGS 里加 'sha256': '...'，下载后就能自动校验文件是否被改过。
    """
    digest = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _is_path_inside(child: Path, parent: Path) -> bool:
    """
    判断 child 路径是否真的位于 parent 目录下。

    这是安全解压的核心判断：压缩包里如果偷偷放了 ../../evil.py，
    拼出来的路径会跑到目标目录外面，我们必须拒绝。
    """
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _safe_extract_zip(zip_ref: zipfile.ZipFile, target_dir: str):
    """
    安全解压 zip 文件，防止压缩包路径穿越。

    标准库的 extractall 很方便，但它不会替我们解释“这个文件是不是跑到
    目标目录外了”。所以这里先逐个检查，再解压。
    """
    target_path = Path(target_dir).resolve()
    for member in zip_ref.infolist():
        member_path = target_path / member.filename
        if not _is_path_inside(member_path, target_path):
            raise ValueError(f"不安全的 zip 路径: {member.filename}")
    zip_ref.extractall(target_dir)


def _safe_extract_tar(tar_ref: tarfile.TarFile, target_dir: str):
    """
    安全解压 tar/tar.gz 文件。

    除了路径穿越，还拒绝符号链接和硬链接。链接文件可能把内容指向目标
    目录外，对初学项目来说没必要冒这个风险。
    """
    target_path = Path(target_dir).resolve()
    for member in tar_ref.getmembers():
        member_path = target_path / member.name
        if not _is_path_inside(member_path, target_path):
            raise ValueError(f"不安全的 tar 路径: {member.name}")
        if member.issym() or member.islnk():
            raise ValueError(f"不允许解压链接文件: {member.name}")
    tar_ref.extractall(target_dir)


def _find_log_file(dataset_dir: str, config: Dict) -> Optional[str]:
    """
    在数据集目录里寻找真正的日志文件。

    有些压缩包解压后会多套一层目录，所以这里用递归搜索。搜索时会避开
    templates/structured 这类标注文件，避免把标签表误当成日志。
    """
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        return None

    expected_names = [
        config.get('log_file'),
        f'{config["name"]}.log',
        f'{config["name"]}.csv',
        f'{config["name"]}.txt',
    ]
    expected_names = [name for name in expected_names if name]

    for expected_name in expected_names:
        for candidate in dataset_path.rglob(expected_name):
            if candidate.is_file():
                return str(candidate)

    for candidate in dataset_path.rglob('*'):
        if not candidate.is_file():
            continue
        lower_name = candidate.name.lower()
        if not lower_name.endswith(('.log', '.txt', '.csv')):
            continue
        if 'template' in lower_name or 'structured' in lower_name:
            continue
        return str(candidate)

    return None


def _find_template_file(dataset_dir: str, config: Dict) -> Optional[str]:
    """
    寻找模板映射文件，例如 HDFS_templates.csv。

    模板映射只告诉我们“EventId 对应哪个模板”，不一定告诉我们每一行日志
    属于哪个 EventId；逐行标签要看 structured 文件。
    """
    template_names = [
        config.get('template_file'),
        f'{config["name"]}_templates.csv',
        f'{config["log_file"]}_templates.csv' if config.get('log_file') else None,
    ]
    template_names = [name for name in template_names if name]

    dataset_path = Path(dataset_dir)
    for template_name in template_names:
        for candidate in dataset_path.rglob(template_name):
            if candidate.is_file():
                return str(candidate)

    for candidate in dataset_path.rglob('*templates*.csv'):
        if candidate.is_file() and 'structured' not in candidate.name.lower():
            return str(candidate)

    return None


def _find_structured_file(dataset_dir: str, log_file: Optional[str]) -> Optional[str]:
    """
    寻找逐行结构化标注文件。

    Loghub 常见格式是 xxx.log_structured.csv，里面通常有 EventId 和
    EventTemplate。只有拿到这种逐行文件，真实数据才可以计算 GA/TA。
    """
    dataset_path = Path(dataset_dir)
    candidates = []

    if log_file:
        log_name = Path(log_file).name
        candidates.extend([
            f'{log_name}_structured.csv',
            f'{Path(log_name).stem}_structured.csv',
        ])

    for expected_name in candidates:
        for candidate in dataset_path.rglob(expected_name):
            if candidate.is_file():
                return str(candidate)

    for candidate in dataset_path.rglob('*structured*.csv'):
        if candidate.is_file():
            return str(candidate)

    return None


def _load_template_mapping(template_file: Optional[str]) -> Optional[Dict[str, str]]:
    """读取 EventId -> Template 的映射表。"""
    if not template_file or not os.path.exists(template_file):
        return None

    mapping = {}
    with open(template_file, 'r', encoding='utf-8', errors='ignore') as f:
        reader = csv.DictReader(f)
        for row in reader:
            event_id = row.get('EventId') or row.get('EventID') or row.get('event_id')
            template = (
                row.get('Template')
                or row.get('EventTemplate')
                or row.get('template')
            )
            if event_id and template:
                mapping[event_id] = template

    return mapping or None


def _load_structured_labels(
    structured_file: Optional[str],
    expected_count: int
) -> Tuple[Optional[List[str]], Optional[List[str]]]:
    """
    从逐行 structured 文件中读取标签和模板。

    返回两个列表：
    - labels: 每行日志的 EventId，用来计算分组准确率 GA
    - templates: 每行日志的真实模板，用来计算模板准确率 TA
    """
    if not structured_file or not os.path.exists(structured_file):
        return None, None

    labels = []
    templates = []
    with open(structured_file, 'r', encoding='utf-8', errors='ignore') as f:
        reader = csv.DictReader(f)
        for row in reader:
            event_id = row.get('EventId') or row.get('EventID') or row.get('event_id')
            template = (
                row.get('EventTemplate')
                or row.get('Template')
                or row.get('template')
            )
            if event_id:
                labels.append(event_id)
            if template:
                templates.append(template)

    # 如果 structured 行数和日志行数对不上，强行计算指标会误导人。
    # 这里宁愿返回 None，也不输出看起来很精确、实际不可信的数字。
    if labels and len(labels) != expected_count:
        labels = None
    if templates and len(templates) != expected_count:
        templates = None

    return labels or None, templates or None


def download_dataset(dataset_key: str, force: bool = False) -> str:
    """
    下载单个数据集。
    
    参数:
        dataset_key (str): 数据集键名（如 'HDFS', 'BGL'）
        force (bool): 是否强制重新下载
    
    返回:
        str: 数据集目录路径
    """
    config = DATASET_CONFIGS[dataset_key]
    dataset_dir = os.path.join(DATASET_DIR, config['name'])
    
    # 不能只看“目录是否存在”。之前 BGL 就遇到过目录在、日志文件不在的情况。
    # 所以这里会真正检查目标日志文件，目录不完整就重新下载或生成合成兜底数据。
    if os.path.exists(dataset_dir) and not force:
        if _find_log_file(dataset_dir, config):
            print(f"[跳过] {config['name']} 已存在且完整: {dataset_dir}")
            return dataset_dir
        print(f"[修复] {config['name']} 目录存在但缺少日志文件，将重新准备数据")
    
    # 创建目录
    os.makedirs(dataset_dir, exist_ok=True)
    
    # 下载文件
    url = config['url']
    filename = os.path.basename(url.split('?')[0])
    download_path = os.path.join(DATASET_DIR, filename)
    
    print(f"[下载] {config['name']} 从 {url}")
    
    try:
        urllib.request.urlretrieve(url, download_path, reporthook=_download_progress)
        print(f"\n[完成] 下载完成: {filename}")
        expected_sha256 = config.get('sha256')
        if expected_sha256:
            actual_sha256 = _sha256_file(download_path)
            if actual_sha256.lower() != expected_sha256.lower():
                raise ValueError(
                    f"SHA256 校验失败: expected={expected_sha256}, actual={actual_sha256}"
                )
    except Exception as e:
        print(f"[错误] 下载失败: {e}")
        # 如果下载失败，创建模拟数据
        return _create_synthetic_dataset(dataset_key, dataset_dir)
    
    # 解压文件
    print(f"[解压] {filename}")
    try:
        if filename.endswith('.zip'):
            with zipfile.ZipFile(download_path, 'r') as zip_ref:
                _safe_extract_zip(zip_ref, dataset_dir)
        elif filename.endswith('.tar.gz') or filename.endswith('.tgz'):
            with tarfile.open(download_path, 'r:gz') as tar_ref:
                _safe_extract_tar(tar_ref, dataset_dir)
        
        # 清理下载文件
        os.remove(download_path)
        _write_data_origin(dataset_dir, 'loghub-download')
        print(f"[完成] 解压完成: {dataset_dir}")
    except Exception as e:
        print(f"[错误] 解压失败: {e}")
        return _create_synthetic_dataset(dataset_key, dataset_dir)
    
    return dataset_dir


def _download_progress(block_num, block_size, total_size):
    """显示下载进度。"""
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(downloaded / total_size * 100, 100)
        bar_len = 40
        filled = int(bar_len * percent / 100)
        bar = '█' * filled + '-' * (bar_len - filled)
        sys.stdout.write(f'\r[{bar}] {percent:.1f}%')
        sys.stdout.flush()


def _create_synthetic_dataset(dataset_key: str, dataset_dir: str) -> str:
    """
    创建合成数据集（当下载失败时使用）。
    
    为了确保项目可以正常运行和评测，当无法从 Zenodo 下载数据集时，
    使用合成的日志数据来替代。合成数据模拟了真实日志的格式和特征。
    
    参数:
        dataset_key (str): 数据集键名
        dataset_dir (str): 数据集目录
    
    返回:
        str: 数据集目录路径
    """
    print(f"[合成] 创建合成数据集: {dataset_key}")
    os.makedirs(dataset_dir, exist_ok=True)
    
    # 合成数据模板
    synthetic_templates = {
        'HDFS': [
            'INFO dfs.DataNode$DataXceiver: Receiving block blk_{block_id} src: {ip}:{port} dest: {ip}:{port}',
            'WARN dfs.DataNode$DataXceiver: Failed to connect to {ip}:{port}',
            'INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: {path} blk_{block_id}',
            'INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: {ip}:{port} is added to blk_{block_id} size {size}',
            'INFO dfs.DataNode$DataXceiver: Received block blk_{block_id} of size {size} from {ip}:{port}',
            'ERROR dfs.DataNode$DataXceiver: Exception in receiving block blk_{block_id}',
            'INFO dfs.FSNamesystem: BLOCK* ask {ip}:{port} to replicate blk_{block_id} to {ip}:{port}',
            'INFO dfs.DataNode$DataXceiver: Receiving block blk_{block_id} src: {ip}:{port} dest: {ip}:{port}',
        ],
        'BGL': [
            'RAS KERNEL: kernel {kernel_info}',
            'RAS EVENT: event {event_info}',
            'RAS CORE: core {core_info}',
            'WARNING KERNEL: kernel warning {warning_info}',
            'FAILURE KERNEL: kernel failure {failure_info}',
            'INFO CONNECTION: connection {conn_info}',
            'ERROR MEMORY: memory error {mem_info}',
        ],
        'OpenStack': [
            'INFO nova.compute.manager: [instance: {instance_id}] {action} complete',
            'ERROR neutron.agent.l3: Router {router_id} {action} failed',
            'WARNING cinder.volume.manager: Volume {volume_id} {action} timeout',
            'INFO keystone.identity.core: User {user_id} {action} successfully',
            'ERROR glance.api.image: Image {image_id} {action} failed: {error_msg}',
            'INFO nova.scheduler.filter: Filter {filter_name} {action}',
        ],
        'Thunderbird': [
            'RAS KERNEL: kernel {kernel_info}',
            'RAS EVENT: event {event_info}',
            'WARNING KERNEL: kernel warning {warning_info}',
            'FAILURE KERNEL: kernel failure {failure_info}',
            'INFO CONNECTION: connection {conn_info}',
            'ERROR MEMORY: memory error {mem_info}',
        ],
        'Hadoop': [
            'INFO mapred.JobClient: Job job_{job_id} completed successfully',
            'INFO mapred.TaskTracker: Launching task attempt_{attempt_id}',
            'WARN mapred.JobTracker: Failed task attempt_{attempt_id}',
            'INFO hdfs.DFSClient: Created {path} with replication {replication}',
            'ERROR mapred.Task: Error running task attempt_{attempt_id}: {error_msg}',
        ],
        'Spark': [
            'INFO SparkContext: Submitted application {app_name}',
            'INFO Executor: Running task {task_id} in stage {stage_id}',
            'WARN BlockManager: Failed to get block {block_id} from {host}',
            'ERROR TaskSchedulerImpl: Lost executor {executor_id}',
            'INFO DAGScheduler: Stage {stage_id} finished in {time} ms',
        ],
        'Zookeeper': [
            'INFO [main] ZooKeeperServer: Server environment: {env_info}',
            'WARN [SyncThread] QuorumPeerMain: {warning_msg}',
            'INFO [NIOWorkerThread] ServerCnxn: Connected to {ip}:{port}',
            'ERROR [main] ZooKeeperServer: Zxid overflow {error_info}',
        ],
        'HPC': [
            'INFO node-{node_id}: Job {job_id} started on {date}',
            'WARN node-{node_id}: High memory usage {usage}% on node {node_id}',
            'ERROR scheduler: Failed to schedule job {job_id}: {error_msg}',
            'INFO node-{node_id}: Job {job_id} completed in {time} seconds',
        ],
        'Linux': [
            'INFO systemd: Started {service_name}',
            'ERR kernel: [UFW BLOCK] {firewall_info}',
            'INFO sshd: Accepted password for {user} from {ip} port {port}',
            'WARN cron: {cron_info}',
            'INFO kernel: [memory] {memory_info}',
        ],
        'Mac': [
            'INFO kernel: {kernel_info}',
            'ERR WindowServer: {windowserver_info}',
            'INFO loginwindow: {login_info}',
            'WARN kernel: {warning_info}',
        ],
        'Windows': [
            'INFO Service Control Manager: The {service_name} service entered the {state} state',
            'ERR Windows Error Reporting: Fault bucket {bucket_id}',
            'INFO Microsoft-Windows-Kernel-Power: The system has resumed from sleep',
            'WARN Microsoft-Windows-DNS-Client: {dns_info}',
        ],
        'Android': [
            'INFO ActivityManager: Displayed {activity_name}: +{time}ms',
            'WARN BatteryStats: {battery_info}',
            'ERROR AndroidRuntime: FATAL EXCEPTION: {exception_info}',
            'INFO ConnectivityService: {connectivity_info}',
        ],
        'HealthApp': [
            'INFO HealthApp: Step count {step_count} at {timestamp}',
            'INFO HealthApp: Heart rate {heart_rate} bpm recorded',
            'WARN HealthApp: Sensor {sensor_name} timeout',
            'INFO HealthApp: Sleep data synced: {sleep_hours} hours',
        ],
        'Apache': [
            'ERR [client {ip}] File does not exist: {path}',
            'ERR [client {ip}] script not found or unable to stat: {path}',
            'WARN [client {ip}] mod_fcgid: read data timeout in {time} seconds',
            'ERR [client {ip}] Invalid URI in request {uri}',
        ],
        'OpenSSH': [
            'INFO Connection from {ip} port {port}',
            'INFO Accepted password for {user} from {ip} port {port}',
            'WARN Did not receive identification string from {ip} port {port}',
            'ERR error: PAM: authentication failure for {user} from {ip}',
        ],
        'Proxifier': [
            'INFO [{app_name}] connecting to {ip}:{port} through {proxy_type}',
            'INFO [{app_name}] connection established: {ip}:{port}',
            'WARN [{app_name}] connection failed: {error_msg}',
            'INFO [{app_name}] connection closed: {ip}:{port}',
        ],
    }
    
    import random
    
    templates = synthetic_templates.get(dataset_key, synthetic_templates['HDFS'])
    
    # 生成合成日志
    log_lines = []
    num_lines = 500  # 每个数据集生成 500 条日志
    
    for i in range(num_lines):
        template = random.choice(templates)
        
        # 替换变量
        log = template
        log = log.replace('{block_id}', f'blk_{random.randint(100000000000, 999999999999)}')
        log = log.replace('{ip}', f'{random.randint(1,255)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}')
        log = log.replace('{port}', str(random.randint(1024, 65535)))
        log = log.replace('{path}', f'/user/{random.choice(["root","admin","hadoop"])}/{random.choice(["data","input","output"])}/file_{random.randint(0,999)}')
        log = log.replace('{size}', str(random.choice([67108864, 134217728, 268435456])))
        log = log.replace('{job_id}', f'{random.randint(202401010000, 202412319999)}_{random.randint(1,9999)}')
        log = log.replace('{task_id}', f'task_{random.randint(1,9999)}')
        log = log.replace('{attempt_id}', f'attempt_{random.randint(20240101000000, 20241231999999)}_{random.randint(1,999)}_{random.randint(0,9)}')
        log = log.replace('{instance_id}', hashlib.md5(str(random.random()).encode()).hexdigest()[:8])
        log = log.replace('{router_id}', hashlib.md5(str(random.random()).encode()).hexdigest()[:8])
        log = log.replace('{volume_id}', hashlib.md5(str(random.random()).encode()).hexdigest()[:8])
        log = log.replace('{user_id}', hashlib.md5(str(random.random()).encode()).hexdigest()[:8])
        log = log.replace('{image_id}', hashlib.md5(str(random.random()).encode()).hexdigest()[:8])
        log = log.replace('{user}', random.choice(['root', 'admin', 'user1', 'ubuntu', 'hadoop']))
        log = log.replace('{service_name}', random.choice(['sshd', 'nginx', 'mysql', 'apache2', 'docker']))
        log = log.replace('{state}', random.choice(['running', 'stopped', 'started']))
        log = log.replace('{app_name}', random.choice(['chrome.exe', 'firefox.exe', 'ssh', 'curl', 'python']))
        log = log.replace('{proxy_type}', random.choice(['HTTPS', 'SOCKS5', 'HTTP']))
        log = log.replace('{error_msg}', random.choice(['Connection refused', 'Timeout', 'Permission denied', 'Not found']))
        log = log.replace('{time}', str(random.randint(100, 5000)))
        log = log.replace('{date}', f'{random.randint(1,28)}/{random.choice(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])}/{random.randint(2020,2026)}')
        log = log.replace('{node_id}', str(random.randint(1, 100)))
        log = log.replace('{replication}', str(random.randint(1, 5)))
        log = log.replace('{stage_id}', str(random.randint(1, 50)))
        log = log.replace('{executor_id}', str(random.randint(1, 20)))
        log = log.replace('{host}', f'host-{random.randint(1,100)}.cluster')
        log = log.replace('{activity_name}', random.choice(['MainActivity', 'SettingsActivity', 'BrowserActivity']))
        log = log.replace('{step_count}', str(random.randint(1000, 15000)))
        log = log.replace('{heart_rate}', str(random.randint(60, 100)))
        log = log.replace('{sensor_name}', random.choice(['accelerometer', 'gyroscope', 'gps']))
        log = log.replace('{sleep_hours}', f'{random.randint(5,9)}.{random.randint(0,9)}')
        log = log.replace('{uri}', random.choice(['/api/v1/users', '/index.html', '/login', '/dashboard']))
        log = log.replace('{bucket_id}', str(random.randint(100000, 999999)))
        log = log.replace('{filter_name}', random.choice(['MemoryFilter', 'CPUFilter', 'DiskFilter']))
        log = log.replace('{action}', random.choice(['started', 'stopped', 'created', 'deleted', 'updated', 'completed']))
        log = log.replace('{timestamp}', f'{random.randint(1000000000, 9999999999)}')
        log = log.replace('{usage}', str(random.randint(70, 99)))
        log = log.replace('{env_info}', f'zookeeper.version={random.randint(3,4)}.{random.randint(0,9)}.{random.randint(0,9)}')
        log = log.replace('{warning_msg}', random.choice(['Connection loss', 'Session expired', 'Reconfig failed']))
        log = log.replace('{conn_info}', f'{random.choice(["TCP","UDP"])} {random.randint(1024,65535)}')
        log = log.replace('{dns_info}', random.choice(['DNS server timeout', 'DNS resolution failed']))
        log = log.replace('{exception_info}', random.choice(['main', 'AsyncTask #1', 'Binder:12345']))
        log = log.replace('{connectivity_info}', random.choice(['WiFi connected', 'Mobile data connected', 'Network lost']))
        log = log.replace('{battery_info}', random.choice(['Low battery', 'Charging', 'Battery ok']))
        log = log.replace('{login_info}', random.choice(['Login Window', 'User logged in', 'Screen locked']))
        log = log.replace('{windowserver_info}', random.choice(['Display sleep', 'Wake from sleep', 'GPU error']))
        log = log.replace('{memory_info}', random.choice(['Out of memory', 'Memory pressure', 'Swap used']))
        log = log.replace('{kernel_info}', random.choice(['EXT4-fs mounted', 'USB device attached', 'PCI device config']))
        log = log.replace('{firewall_info}', random.choice(['IN=eth0 SRC=10.0.0.1 DST=10.0.0.2', 'IN=eth0 SRC=192.168.1.1']))
        log = log.replace('{cron_info}', random.choice(['(root) CMD (ls /tmp)', '(admin) CMD (backup.sh)']))
        log = log.replace('{app_name}', random.choice(['chrome.exe', 'firefox.exe', 'ssh', 'curl']))
        log = log.replace('{sleep_hours}', f'{random.randint(5,9)}.{random.randint(0,9)}')
        
        # 添加时间戳前缀
        date_str = f'{random.randint(1,31):02d}{random.choice(["0102","0304","0506","0708","0910","1112"])}{random.randint(1,28):02d}'
        time_str = f'{random.randint(0,23):02d}{random.randint(0,59):02d}{random.randint(0,59):02d}'
        
        log_lines.append(f'{date_str} {time_str} {log}')
    
    # 写入日志文件
    config = DATASET_CONFIGS[dataset_key]
    log_file = os.path.join(dataset_dir, f'{config["name"]}.log')
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_lines))
    
    # 如果有标签，生成模板文件
    if DATASET_CONFIGS[dataset_key]['has_labels']:
        # 从合成数据中提取模板
        unique_templates = set()
        for template in templates:
            # 标准化模板（将变量替换为 <*>）
            normalized = re.sub(r'\{[^}]+\}', '<*>', template)
            unique_templates.add(normalized)
        
        template_name = config.get('template_file') or f'{config["name"]}_templates.csv'
        template_file = os.path.join(dataset_dir, template_name)
        with open(template_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['EventId', 'Template', 'Occurrences'])
            for i, tpl in enumerate(sorted(unique_templates)):
                writer.writerow([f'E{i+1}', tpl, random.randint(50, 200)])
    
    _write_data_origin(dataset_dir, 'synthetic-fallback')
    print(f"[完成] 合成数据集已创建: {dataset_dir} ({num_lines} 条日志)")
    return dataset_dir


def load_dataset(dataset_key: str) -> Dict:
    """
    加载数据集，返回日志内容和标签。
    
    参数:
        dataset_key (str): 数据集键名
    
    返回:
        Dict: 包含以下键：
            - 'name': 数据集名称
            - 'log_lines': 日志内容列表（仅内容部分，已去除时间戳等前缀）
            - 'raw_lines': 原始日志行列表
            - 'ground_truth': 标注的模板列表（如果有）
            - 'config': 数据集配置
    """
    config = DATASET_CONFIGS[dataset_key]
    dataset_dir = os.path.join(DATASET_DIR, config['name'])
    
    # 如果数据集不存在，或目录存在但没有日志文件，就自动准备数据。
    # force=True 只在“目录坏了”的情况下使用，避免每次都重新下载。
    if not os.path.exists(dataset_dir):
        download_dataset(dataset_key)

    log_file = _find_log_file(dataset_dir, config)
    if log_file is None:
        download_dataset(dataset_key, force=True)
        log_file = _find_log_file(dataset_dir, config)
    
    if log_file is None:
        print(f"[错误] 找不到日志文件: {dataset_dir}")
        return None
    
    # 读取日志文件
    raw_lines = []
    with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line:
                raw_lines.append(line)
    
    # 提取日志内容（去除时间戳等前缀）
    log_lines = []
    pattern = re.compile(config['regex']) if 'regex' in config else None
    
    for line in raw_lines:
        if pattern:
            match = pattern.search(line)
            if match:
                content = match.group(config['content_group']).strip()
                if content:
                    log_lines.append(content)
                else:
                    log_lines.append(line)
            else:
                log_lines.append(line)
        else:
            log_lines.append(line)
    
    template_file = _find_template_file(dataset_dir, config)
    structured_file = _find_structured_file(dataset_dir, log_file)
    template_mapping = _load_template_mapping(template_file)
    gt_labels, gt_templates = _load_structured_labels(structured_file, len(raw_lines))
    
    return {
        'name': config['name'],
        'log_lines': log_lines,
        'raw_lines': raw_lines,
        'ground_truth': template_mapping,
        'ground_truth_labels': gt_labels,
        'ground_truth_templates': gt_templates,
        'label_source': 'structured' if gt_labels else 'template-mapping-only' if template_mapping else None,
        'config': config,
        'dataset_dir': dataset_dir,
        'log_file': log_file,
        'template_file': template_file,
        'structured_file': structured_file,
        'data_origin': _read_data_origin(dataset_dir),
        'total_lines': len(raw_lines)
    }


def download_all_datasets(force: bool = False) -> Dict[str, str]:
    """
    下载所有数据集。
    
    参数:
        force (bool): 是否强制重新下载
    
    返回:
        Dict[str, str]: 数据集键名到目录路径的映射
    """
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    results = {}
    for key in DATASET_CONFIGS:
        try:
            dataset_dir = download_dataset(key, force=force)
            results[key] = dataset_dir
        except Exception as e:
            print(f"[错误] 下载数据集 {key} 失败: {e}")
    
    return results


def get_dataset_list() -> List[Dict]:
    """
    获取所有可用数据集的列表。
    
    返回:
        List[Dict]: 数据集信息列表
    """
    datasets = []
    for key, config in DATASET_CONFIGS.items():
        datasets.append({
            'key': key,
            'name': config['name'],
            'description': config['description'],
            'category': config['category'],
            'has_labels': config['has_labels'],
        })
    return datasets


if __name__ == '__main__':
    print("=" * 60)
    print("Loghub 数据集管理")
    print("=" * 60)
    
    # 列出所有数据集
    print("\n可用数据集:")
    for ds in get_dataset_list():
        label = "✓ 有标签" if ds['has_labels'] else "✗ 无标签"
        print(f"  [{ds['key']:12s}] {ds['name']:15s} - {ds['description']:20s} ({label})")
    
    # 下载所有数据集
    print("\n开始下载数据集...")
    results = download_all_datasets()
    print(f"\n下载完成: {len(results)}/{len(DATASET_CONFIGS)} 个数据集")
