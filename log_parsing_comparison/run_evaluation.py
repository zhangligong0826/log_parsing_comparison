#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
日志解析算法对比评测 - 精简版
================================

直接使用合成数据运行评测，避免大文件下载。
"""

import os
import sys
import json
import csv
import time
import random
import re
import hashlib
import argparse
from collections import defaultdict
from datetime import datetime
from typing import List, Dict, Tuple

from log_parsing_comparison.utils.config import PROJECT_ROOT, RESULTS_DIR

from log_parsing_comparison.parsers.drain import DrainParser
from log_parsing_comparison.parsers.logppt import LogPPTParser
from log_parsing_comparison.parsers.lilac import LILACParser
from log_parsing_comparison.evaluation.metrics import (
    compute_group_accuracy as compute_group_accuracy_detail,
    compute_template_accuracy,
)


# ============================================================
# 合成数据集定义（16个数据集的日志模板）
# ============================================================
DATASETS = {
    'HDFS': {
        'description': 'Hadoop分布式文件系统日志',
        'category': '分布式系统',
        'has_labels': True,
        'templates': [
            'INFO dfs.DataNode$DataXceiver: Receiving block blk_{block_id} src: {ip}:{port} dest: {ip}:{port}',
            'WARN dfs.DataNode$DataXceiver: Failed to connect to {ip}:{port}',
            'INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: {path} blk_{block_id}',
            'INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: {ip}:{port} is added to blk_{block_id} size {size}',
            'INFO dfs.DataNode$DataXceiver: Received block blk_{block_id} of size {size} from {ip}:{port}',
            'ERROR dfs.DataNode$DataXceiver: Exception in receiving block blk_{block_id}',
            'INFO dfs.FSNamesystem: BLOCK* ask {ip}:{port} to replicate blk_{block_id} to {ip}:{port}',
        ],
    },
    'BGL': {
        'description': 'Blue Gene/L超级计算机日志',
        'category': '超级计算机',
        'has_labels': True,
        'templates': [
            'RAS KERNEL: kernel {kernel_info}',
            'RAS EVENT: event {event_info}',
            'RAS CORE: core {core_info}',
            'WARNING KERNEL: kernel warning {warning_info}',
            'FAILURE KERNEL: kernel failure {failure_info}',
            'INFO CONNECTION: connection {conn_info}',
            'ERROR MEMORY: memory error {mem_info}',
        ],
    },
    'OpenStack': {
        'description': 'OpenStack基础设施日志',
        'category': '分布式系统',
        'has_labels': True,
        'templates': [
            'INFO nova.compute.manager: [instance: {instance_id}] {action} complete',
            'ERROR neutron.agent.l3: Router {router_id} {action} failed',
            'WARNING cinder.volume.manager: Volume {volume_id} {action} timeout',
            'INFO keystone.identity.core: User {user_id} {action} successfully',
            'ERROR glance.api.image: Image {image_id} {action} failed: {error_msg}',
            'INFO nova.scheduler.filter: Filter {filter_name} {action}',
        ],
    },
    'Thunderbird': {
        'description': 'Thunderbird超级计算机日志',
        'category': '超级计算机',
        'has_labels': True,
        'templates': [
            'RAS KERNEL: kernel {kernel_info}',
            'RAS EVENT: event {event_info}',
            'WARNING KERNEL: kernel warning {warning_info}',
            'FAILURE KERNEL: kernel failure {failure_info}',
            'INFO CONNECTION: connection {conn_info}',
            'ERROR MEMORY: memory error {mem_info}',
        ],
    },
    'Hadoop': {
        'description': 'Hadoop MapReduce日志',
        'category': '分布式系统',
        'has_labels': True,
        'templates': [
            'INFO mapred.JobClient: Job job_{job_id} completed successfully',
            'INFO mapred.TaskTracker: Launching task attempt_{attempt_id}',
            'WARN mapred.JobTracker: Failed task attempt_{attempt_id}',
            'INFO hdfs.DFSClient: Created {path} with replication {replication}',
            'ERROR mapred.Task: Error running task attempt_{attempt_id}: {error_msg}',
        ],
    },
    'Spark': {
        'description': 'Spark任务日志',
        'category': '分布式系统',
        'has_labels': False,
        'templates': [
            'INFO SparkContext: Submitted application {app_name}',
            'INFO Executor: Running task {task_id} in stage {stage_id}',
            'WARN BlockManager: Failed to get block {block_id} from {host}',
            'ERROR TaskSchedulerImpl: Lost executor {executor_id}',
            'INFO DAGScheduler: Stage {stage_id} finished in {time} ms',
        ],
    },
    'Zookeeper': {
        'description': 'ZooKeeper服务日志',
        'category': '分布式系统',
        'has_labels': False,
        'templates': [
            'INFO [main] ZooKeeperServer: Server environment: {env_info}',
            'WARN [SyncThread] QuorumPeerMain: {warning_msg}',
            'INFO [NIOWorkerThread] ServerCnxn: Connected to {ip}:{port}',
            'ERROR [main] ZooKeeperServer: Zxid overflow {error_info}',
        ],
    },
    'HPC': {
        'description': '高性能集群日志',
        'category': '超级计算机',
        'has_labels': False,
        'templates': [
            'INFO node-{node_id}: Job {job_id} started on {date}',
            'WARN node-{node_id}: High memory usage {usage}% on node {node_id}',
            'ERROR scheduler: Failed to schedule job {job_id}: {error_msg}',
            'INFO node-{node_id}: Job {job_id} completed in {time} seconds',
        ],
    },
    'Linux': {
        'description': 'Linux系统日志',
        'category': '操作系统',
        'has_labels': False,
        'templates': [
            'INFO systemd: Started {service_name}',
            'ERR kernel: [UFW BLOCK] {firewall_info}',
            'INFO sshd: Accepted password for {user} from {ip} port {port}',
            'WARN cron: {cron_info}',
            'INFO kernel: [memory] {memory_info}',
        ],
    },
    'Mac': {
        'description': 'Mac OS日志',
        'category': '操作系统',
        'has_labels': False,
        'templates': [
            'INFO kernel: {kernel_info}',
            'ERR WindowServer: {windowserver_info}',
            'INFO loginwindow: {login_info}',
            'WARN kernel: {warning_info}',
        ],
    },
    'Windows': {
        'description': 'Windows事件日志',
        'category': '操作系统',
        'has_labels': False,
        'templates': [
            'INFO Service Control Manager: The {service_name} service entered the {state} state',
            'ERR Windows Error Reporting: Fault bucket {bucket_id}',
            'INFO Microsoft-Windows-Kernel-Power: The system has resumed from sleep',
            'WARN Microsoft-Windows-DNS-Client: {dns_info}',
        ],
    },
    'Android': {
        'description': 'Android框架日志',
        'category': '移动系统',
        'has_labels': False,
        'templates': [
            'INFO ActivityManager: Displayed {activity_name}: +{time}ms',
            'WARN BatteryStats: {battery_info}',
            'ERROR AndroidRuntime: FATAL EXCEPTION: {exception_info}',
            'INFO ConnectivityService: {connectivity_info}',
        ],
    },
    'HealthApp': {
        'description': '健康应用日志',
        'category': '移动系统',
        'has_labels': False,
        'templates': [
            'INFO HealthApp: Step count {step_count} at {timestamp}',
            'INFO HealthApp: Heart rate {heart_rate} bpm recorded',
            'WARN HealthApp: Sensor {sensor_name} timeout',
            'INFO HealthApp: Sleep data synced: {sleep_hours} hours',
        ],
    },
    'Apache': {
        'description': 'Apache Web服务器错误日志',
        'category': '服务器应用',
        'has_labels': False,
        'templates': [
            'ERR [client {ip}] File does not exist: {path}',
            'ERR [client {ip}] script not found or unable to stat: {path}',
            'WARN [client {ip}] mod_fcgid: read data timeout in {time} seconds',
            'ERR [client {ip}] Invalid URI in request {uri}',
        ],
    },
    'OpenSSH': {
        'description': 'OpenSSH服务器日志',
        'category': '服务器应用',
        'has_labels': False,
        'templates': [
            'INFO Connection from {ip} port {port}',
            'INFO Accepted password for {user} from {ip} port {port}',
            'WARN Did not receive identification string from {ip} port {port}',
            'ERR error: PAM: authentication failure for {user} from {ip}',
        ],
    },
    'Proxifier': {
        'description': 'Proxifier软件日志',
        'category': '独立软件',
        'has_labels': False,
        'templates': [
            'INFO [{app_name}] connecting to {ip}:{port} through {proxy_type}',
            'INFO [{app_name}] connection established: {ip}:{port}',
            'WARN [{app_name}] connection failed: {error_msg}',
            'INFO [{app_name}] connection closed: {ip}:{port}',
        ],
    },
}


def _fill_template(template: str) -> str:
    """用随机值填充模板中的变量占位符。"""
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
    log = log.replace('{date}', f'{random.randint(1,28)}/{random.choice(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])}/{random.randint(2020,2026)}')
    log = log.replace('{kernel_info}', random.choice(['EXT4-fs mounted', 'USB device attached', 'PCI device config']))
    log = log.replace('{event_info}', random.choice(['EVENT_ID=1001 type=hardware', 'EVENT_ID=2002 type=software']))
    log = log.replace('{core_info}', random.choice(['CORE_ID=0 status=ok', 'CORE_ID=1 status=error']))
    log = log.replace('{warning_info}', random.choice(['temperature high', 'voltage low', 'clock skew']))
    log = log.replace('{failure_info}', random.choice(['memory ECC error', 'CPU fault', 'I/O timeout']))
    log = log.replace('{mem_info}', random.choice(['page allocation failure', 'slab corruption', 'out of memory']))
    log = log.replace('{app_name}', random.choice(['chrome.exe', 'firefox.exe', 'ssh', 'curl', 'python']))
    return log


def generate_dataset_logs(dataset_key: str, num_logs: int = 500) -> Tuple[List[str], List[str]]:
    """
    生成数据集的日志和对应的 ground truth 标签。
    
    返回:
        (log_lines, gt_labels): 日志内容列表和标签列表
    """
    ds = DATASETS[dataset_key]
    templates = ds['templates']
    
    log_lines = []
    gt_labels = []
    
    for _ in range(num_logs):
        tpl = random.choice(templates)
        log = _fill_template(tpl)
        
        # 生成 ground truth 标签（将变量替换为 <*>）
        gt_label = re.sub(r'\{[^}]+\}', '<*>', tpl)
        
        log_lines.append(log)
        gt_labels.append(gt_label)
    
    return log_lines, gt_labels


def compute_group_accuracy(parsed_templates: List[str], gt_labels: List[str]) -> float:
    """计算严格分组准确率，拆分和合并错误都会被惩罚。"""
    return compute_group_accuracy_detail(parsed_templates, gt_labels)['accuracy']


def run_evaluation(num_logs_per_dataset: int = 500):
    """
    运行合成数据上的简化模拟评测。

    注意：这里的 LogPPT 和 LILAC 是可离线运行的规则模拟版本，
    不是原论文的预训练模型或真实 LLM API 版本。这个入口适合教学、
    回归测试和算法框架对比，不应直接当作论文复现实验结论。
    """
    print("=" * 80)
    print("  日志解析算法对比评测 - 简化模拟版 (Drain vs LogPPT vs LILAC)")
    print("=" * 80)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("  评估口径: synthetic-simulation")
    print("  说明: LogPPT/LILAC 为规则模拟实现，不是原论文完整模型或真实 LLM 调用")
    print(f"  每个数据集日志数: {num_logs_per_dataset}")
    print(f"  数据集数量: {len(DATASETS)}")
    print()
    
    all_results = []
    
    for ds_key, ds_config in DATASETS.items():
        print(f"\n{'─'*60}")
        print(f"  数据集: {ds_key} ({ds_config['description']}) [{ds_config['category']}]")
        print(f"{'─'*60}")
        
        # 生成数据
        log_lines, gt_labels = generate_dataset_logs(ds_key, num_logs_per_dataset)
        unique_gt = len(set(gt_labels))
        print(f"  日志数: {len(log_lines)}, 唯一模板数: {unique_gt}")
        
        ds_result = {
            'dataset_key': ds_key,
            'description': ds_config['description'],
            'category': ds_config['category'],
            'has_labels': ds_config['has_labels'],
            'evaluation_mode': 'synthetic-simulation',
            'total_logs': len(log_lines),
            'unique_gt_templates': unique_gt,
            'parser_results': {}
        }
        
        # === Drain ===
        print(f"  [Drain] ", end='', flush=True)
        t0 = time.time()
        drain = DrainParser(depth=4, sim_threshold=0.5)
        drain_result = drain.parse_batch(log_lines)
        drain_time = time.time() - t0
        drain_ga = compute_group_accuracy(drain_result['templates'], gt_labels)
        drain_templates = len(set(drain_result['templates']))
        drain_speed = len(log_lines) / drain_time if drain_time > 0 else 0
        print(f"GA={drain_ga:.4f}, 模板数={drain_templates}, 速度={drain_speed:.0f} logs/s ({drain_time:.2f}s)")
        
        ds_result['parser_results']['Drain'] = {
            'group_accuracy': drain_ga,
            'unique_templates': drain_templates,
            'time_elapsed': drain_time,
            'logs_per_second': drain_speed,
        }
        
        # === LogPPT ===
        print(f"  [LogPPT]", end='', flush=True)
        t0 = time.time()
        logppt = LogPPTParser()
        logppt_result = logppt.parse_batch(log_lines)
        logppt_time = time.time() - t0
        logppt_ga = compute_group_accuracy(logppt_result['templates'], gt_labels)
        logppt_templates = len(set(logppt_result['templates']))
        logppt_speed = len(log_lines) / logppt_time if logppt_time > 0 else 0
        print(f" GA={logppt_ga:.4f}, 模板数={logppt_templates}, 速度={logppt_speed:.0f} logs/s ({logppt_time:.2f}s)")
        
        ds_result['parser_results']['LogPPT'] = {
            'group_accuracy': logppt_ga,
            'unique_templates': logppt_templates,
            'time_elapsed': logppt_time,
            'logs_per_second': logppt_speed,
        }
        
        # === LILAC ===
        print(f"  [LILAC] ", end='', flush=True)
        t0 = time.time()
        lilac = LILACParser(use_llm=False, cache_enabled=True)
        lilac.offline_phase(log_lines)
        lilac_result = lilac.parse_batch(log_lines)
        lilac_time = time.time() - t0
        lilac_ga = compute_group_accuracy(lilac_result['templates'], gt_labels)
        lilac_templates = len(set(lilac_result['templates']))
        lilac_speed = len(log_lines) / lilac_time if lilac_time > 0 else 0
        cache_stats = lilac.kn_cache.get_stats()
        print(f"GA={lilac_ga:.4f}, 模板数={lilac_templates}, 速度={lilac_speed:.0f} logs/s, 缓存命中率={cache_stats['hit_rate']:.1%} ({lilac_time:.2f}s)")
        
        ds_result['parser_results']['LILAC'] = {
            'group_accuracy': lilac_ga,
            'unique_templates': lilac_templates,
            'time_elapsed': lilac_time,
            'logs_per_second': lilac_speed,
            'cache_hit_rate': cache_stats['hit_rate'],
        }
        
        all_results.append(ds_result)
    
    # ============================================================
    # 输出汇总表格
    # ============================================================
    print(f"\n\n{'='*100}")
    print(f"  评测结果汇总表")
    print(f"{'='*100}")
    
    header = f"{'数据集':<12} {'类别':<10} {'日志数':>5} {'GT模板':>5}"
    for name in ['Drain', 'LogPPT', 'LILAC']:
        header += f" │ {name+' GA':>8} {name+' 模板':>6} {name+' 速度':>8}"
    print(header)
    print('─' * 100)
    
    for r in all_results:
        row = f"{r['dataset_key']:<12} {r['category']:<10} {r['total_logs']:>5} {r['unique_gt_templates']:>5}"
        for name in ['Drain', 'LogPPT', 'LILAC']:
            pr = r['parser_results'][name]
            row += f" │ {pr['group_accuracy']:>8.4f} {pr['unique_templates']:>6} {pr['logs_per_second']:>7.0f}"
        print(row)
    
    # 平均值
    print('─' * 100)
    avg_row = f"{'平均值':<12} {'':<10} {'':>5} {'':>5}"
    for name in ['Drain', 'LogPPT', 'LILAC']:
        gas = [r['parser_results'][name]['group_accuracy'] for r in all_results]
        speeds = [r['parser_results'][name]['logs_per_second'] for r in all_results]
        avg_ga = sum(gas) / len(gas)
        avg_speed = sum(speeds) / len(speeds)
        avg_row += f" │ {avg_ga:>8.4f} {'':>6} {avg_speed:>7.0f}"
    print(avg_row)
    print(f"{'='*100}")
    
    # ============================================================
    # 保存结果
    # ============================================================
    # CSV
    os.makedirs(RESULTS_DIR, exist_ok=True)

    csv_path = os.path.join(RESULTS_DIR, 'evaluation_results.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['数据集', '类别', '描述', '日志数', 'GT模板数',
                        'Drain-GA', 'Drain-模板数', 'Drain-速度', 'Drain-耗时',
                        'LogPPT-GA', 'LogPPT-模板数', 'LogPPT-速度', 'LogPPT-耗时',
                        'LILAC-GA', 'LILAC-模板数', 'LILAC-速度', 'LILAC-耗时', 'LILAC-缓存命中率'])
        for r in all_results:
            dr = r['parser_results']['Drain']
            lr = r['parser_results']['LogPPT']
            llr = r['parser_results']['LILAC']
            writer.writerow([
                r['dataset_key'], r['category'], r['description'],
                r['total_logs'], r['unique_gt_templates'],
                f"{dr['group_accuracy']:.4f}", dr['unique_templates'], f"{dr['logs_per_second']:.1f}", f"{dr['time_elapsed']:.2f}",
                f"{lr['group_accuracy']:.4f}", lr['unique_templates'], f"{lr['logs_per_second']:.1f}", f"{lr['time_elapsed']:.2f}",
                f"{llr['group_accuracy']:.4f}", llr['unique_templates'], f"{llr['logs_per_second']:.1f}", f"{llr['time_elapsed']:.2f}",
                f"{llr.get('cache_hit_rate', 0):.4f}",
            ])
    print(f"\n  CSV 结果: {csv_path}")
    
    # JSON
    json_path = os.path.join(RESULTS_DIR, 'evaluation_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"  JSON 结果: {json_path}")
    
    # 生成图表
    try:
        os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/log_parsing_comparison_matplotlib')
        os.environ.setdefault('XDG_CACHE_HOME', '/private/tmp/log_parsing_comparison_cache')
        os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)
        os.makedirs(os.environ['XDG_CACHE_HOME'], exist_ok=True)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        
        datasets = [r['dataset_key'] for r in all_results]
        x = np.arange(len(datasets))
        width = 0.25
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        
        fig, axes = plt.subplots(2, 1, figsize=(16, 10))
        
        # 图1: 分组准确率
        ax1 = axes[0]
        for i, name in enumerate(['Drain', 'LogPPT', 'LILAC']):
            values = [r['parser_results'][name]['group_accuracy'] for r in all_results]
            ax1.bar(x + i * width, values, width, label=name, color=colors[i])
        ax1.set_ylabel('Group Accuracy', fontsize=12)
        ax1.set_title('Log Parsing Group Accuracy Comparison (Drain vs LogPPT vs LILAC)', fontsize=14)
        ax1.set_xticks(x + width)
        ax1.set_xticklabels(datasets, rotation=45, ha='right', fontsize=9)
        ax1.legend(fontsize=11)
        ax1.set_ylim(0, 1.15)
        ax1.grid(axis='y', alpha=0.3)
        
        # 图2: 解析速度
        ax2 = axes[1]
        for i, name in enumerate(['Drain', 'LogPPT', 'LILAC']):
            values = [r['parser_results'][name]['logs_per_second'] for r in all_results]
            ax2.bar(x + i * width, values, width, label=name, color=colors[i])
        ax2.set_ylabel('Speed (logs/s)', fontsize=12)
        ax2.set_title('Log Parsing Speed Comparison (Drain vs LogPPT vs LILAC)', fontsize=14)
        ax2.set_xticks(x + width)
        ax2.set_xticklabels(datasets, rotation=45, ha='right', fontsize=9)
        ax2.legend(fontsize=11)
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        chart_path = os.path.join(RESULTS_DIR, 'comparison_chart.png')
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  图表: {chart_path}")
    except Exception as e:
        print(f"  [警告] 图表生成失败: {e}")
    
    return all_results


def run_loghub_evaluation(num_logs_per_dataset: int = 500):
    """
    运行本地/下载的 Loghub 数据解析冒烟评测。

    如果 loader 找到逐行 structured 标注，就会计算 GA/TA；如果没有逐行
    标签，就只报告模板数量、解析速度和 LILAC 缓存命中率。若下载失败，
    downloader 会创建合成兜底数据，结果中的 data_origin 会标明这一点。
    """
    from log_parsing_comparison.datasets.downloader import DATASET_CONFIGS, load_dataset

    print("=" * 80)
    print("  Loghub 数据解析冒烟评测 - 无逐行标签时不计算 GA")
    print("=" * 80)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  每个数据集最多读取: {num_logs_per_dataset}")
    print()

    all_results = []

    for ds_key, ds_config in DATASET_CONFIGS.items():
        loaded = load_dataset(ds_key)
        if not loaded:
            continue

        log_lines = loaded['log_lines'][:num_logs_per_dataset]
        gt_labels = loaded.get('ground_truth_labels')
        gt_templates = loaded.get('ground_truth_templates')
        if gt_labels:
            gt_labels = gt_labels[:len(log_lines)]
        if gt_templates:
            gt_templates = gt_templates[:len(log_lines)]
        if not log_lines:
            continue

        print(f"\n{'─'*60}")
        print(f"  数据集: {ds_key} ({ds_config['description']})")
        print(f"{'─'*60}")
        label_text = loaded.get('label_source') or '无逐行标签'
        print(f"  日志数: {len(log_lines)}, 标签来源: {label_text}, 数据来源: {loaded.get('data_origin')}")

        ds_result = {
            'dataset_key': ds_key,
            'description': ds_config['description'],
            'category': ds_config['category'],
            'evaluation_mode': 'loghub-real-data' if gt_labels else 'loghub-smoke-no-line-labels',
            'data_origin': loaded.get('data_origin'),
            'label_source': loaded.get('label_source'),
            'total_logs': len(log_lines),
            'parser_results': {}
        }

        for parser_name, parser in [
            ('Drain', DrainParser(depth=4, sim_threshold=0.5)),
            ('LogPPT', LogPPTParser()),
            ('LILAC', LILACParser(use_llm=False, cache_enabled=True)),
        ]:
            print(f"  [{parser_name:<6}]", end='', flush=True)
            t0 = time.time()
            if parser_name == 'LILAC':
                parser.offline_phase(log_lines)
            result = parser.parse_batch(log_lines)
            elapsed = time.time() - t0
            unique_templates = len(set(result['templates']))
            speed = len(log_lines) / elapsed if elapsed > 0 else 0
            ga = (
                compute_group_accuracy(result['templates'], gt_labels)
                if gt_labels else None
            )
            ta = (
                compute_template_accuracy(result['templates'], gt_templates)['accuracy']
                if gt_templates else None
            )

            parser_result = {
                'group_accuracy': ga,
                'template_accuracy': ta,
                'unique_templates': unique_templates,
                'time_elapsed': elapsed,
                'logs_per_second': speed,
            }
            if parser_name == 'LILAC':
                parser_result['cache_hit_rate'] = parser.kn_cache.get_stats()['hit_rate']

            ds_result['parser_results'][parser_name] = parser_result
            metric_text = ''
            if ga is not None:
                metric_text += f" GA={ga:.4f}"
            if ta is not None:
                metric_text += f" TA={ta:.4f}"
            print(f"{metric_text} 模板数={unique_templates}, 速度={speed:.0f} logs/s ({elapsed:.2f}s)")

        all_results.append(ds_result)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, 'loghub_unlabeled_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  JSON 结果: {json_path}")

    return all_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='日志解析算法对比评测')
    parser.add_argument(
        '--source',
        choices=['synthetic', 'loghub'],
        default='synthetic',
        help='synthetic 为简化合成评测；loghub 为本地/下载数据冒烟评测'
    )
    parser.add_argument(
        '--num-logs',
        type=int,
        default=500,
        help='每个数据集使用的日志条数'
    )
    args = parser.parse_args()

    random.seed(42)  # 固定随机种子，确保结果可复现
    if args.source == 'synthetic':
        results = run_evaluation(num_logs_per_dataset=args.num_logs)
    else:
        results = run_loghub_evaluation(num_logs_per_dataset=args.num_logs)
