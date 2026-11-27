# -*- coding: utf-8 -*-
"""
实验运行日志模块。

依据课程《数据存储预处理技巧》的规范：
    - 每次实验的参数设置统一归入 log 文件，并保留全部过往记录；
    - 追加式写入，旧记录永不覆盖；
    - 多行记录以"========"分割，置于文件最底部；
    - 实验产出按"运行时间戳-数据集名"目录归档，文件名保留组别/类别关键字。

用法：
    from explog import RunLogger

    logger = RunLogger('run_experiment', 'O-HAZE')
    logger.log_params(vars(args))            # 运行开始时记录参数
    logger.log_result({'psnr_dcp': 16.01})   # 运行结束时记录结果摘要
    run_dir = logger.run_dir                 # 本次运行产出目录
"""

import datetime
import json
import os
import shutil


class RunLogger:
    """单次实验运行的日志与产出目录管理。"""

    def __init__(self, script_name, dataset_name, results_root=None):
        """初始化运行目录与日志句柄。

        Args:
            script_name: 脚本名（如 run_experiment / run_ablation）。
            dataset_name: 数据集名（如 O-HAZE）。
            results_root: 结果根目录，默认本文件同级的 results。
        """
        base = os.path.dirname(os.path.abspath(__file__))
        self.results_root = results_root or os.path.join(base, 'results')
        self.script_name = script_name
        self.dataset_name = dataset_name

        self.timestamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        # 目录名保留"时间戳_脚本_数据集"关键字（技巧3.1）
        self.run_dir = os.path.join(self.results_root, 'runs',
                                    f'{self.timestamp}_{script_name}_{dataset_name}')
        os.makedirs(self.run_dir, exist_ok=True)

        self.log_file = os.path.join(self.results_root, 'experiments.log')

    def _append(self, text):
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(text)

    def log_params(self, params):
        """记录本次运行的参数配置（运行开始时调用）。"""
        now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        lines = [
            '=' * 72 + '\n',
            f'[{now}] {self.script_name} | {self.dataset_name} | run={self.timestamp}\n',
        ]
        for k, v in params.items():
            lines.append(f'  param  {k} = {v}\n')
        lines.append(f'  output run_dir = {os.path.relpath(self.run_dir, self.results_root)}\n')
        self._append(''.join(lines))

    def log_result(self, summary):
        """记录结果摘要（运行结束时调用）。summary: dict 或 str。"""
        now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        lines = [f'[{now}] {self.script_name} | {self.dataset_name} DONE\n']
        if isinstance(summary, dict):
            for k, v in summary.items():
                lines.append(f'  result {k} = {v}\n')
        else:
            for ln in str(summary).splitlines():
                lines.append(f'  result {ln}\n')
        self._append(''.join(lines) + '\n')

    def save_artifact(self, src_path, top_level_name=None):
        """把本次产出归档到运行目录，并同步一份到 results 顶层固定名（供汇总读取）。

        Args:
            src_path: 待归档文件（一般已在 run_dir 中，则仅做顶层同步）。
            top_level_name: 顶层固定文件名；None 表示不同步顶层。
        """
        src = os.path.abspath(src_path)
        if os.path.dirname(src) != os.path.abspath(self.run_dir):
            shutil.copy2(src, os.path.join(self.run_dir, os.path.basename(src)))
        if top_level_name:
            shutil.copy2(src, os.path.join(self.results_root, top_level_name))

    def json_dump(self, data, name):
        """把结构化结果写入运行目录的 json 文件。"""
        path = os.path.join(self.run_dir, name)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return path