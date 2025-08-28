# 基于BERT的恶意URL检测项目 - 数据处理模块
import os
import pandas as pd
import numpy as np
import torch
import sys
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer
from urllib.parse import urlparse
import hashlib
import logging
from logging.handlers import RotatingFileHandler
from collections import defaultdict
import json
from typing import Dict, Tuple, Optional


class URLPreprocessor:
    """URL数据预处理与统计分析工具（增强版）"""

    def __init__(self,
                 bert_model_path: Optional[str] = None,
                 max_len: int = 64,
                 log_level: int = logging.INFO):
        self.max_len = max_len
        self.stats = defaultdict(dict)
        self._setup_logging(log_level)
        self.tokenizer = self._load_tokenizer(bert_model_path)

    def _setup_logging(self, log_level: int):
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        if not self.logger.handlers:
            self.logger.setLevel(log_level)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler = RotatingFileHandler(
                'url_preprocessor.log',
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding='utf-8'
            )
            file_handler.setFormatter(formatter)
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)
        self.logger.debug("日志系统初始化完成")

    def _load_tokenizer(self, model_path: Optional[str]) -> BertTokenizer:
        try:
            if model_path and os.path.exists(model_path):
                self.logger.info(f"从本地加载BERT tokenizer: {model_path}")
                return BertTokenizer.from_pretrained(model_path, local_files_only=True)
            else:
                self.logger.info("使用默认的BERT-base-uncased tokenizer")
                return BertTokenizer.from_pretrained('bert-base-uncased')
        except Exception as e:
            self.logger.error(f"加载tokenizer失败: {str(e)}", exc_info=True)
            raise

    @staticmethod
    def _hash_str(s: str, length: int = 3) -> str:
        return hashlib.md5(s.encode()).hexdigest()[:length]

    def anonymize_url(self, url: str) -> str:
        try:
            parsed = urlparse(str(url).strip())
            domain = '.'.join([self._hash_str(part) for part in parsed.netloc.split('.') if part])
            path = '/' + '/'.join([self._hash_str(seg) for seg in parsed.path.split('/') if seg])
            query = ''
            if parsed.query:
                params = []
                for param in parsed.query.split('&'):
                    if '=' in param:
                        k, v = param.split('=', 1)
                        params.append(f"{self._hash_str(k)}={self._hash_str(v)}")
                query = '?' + '&'.join(params)
            return f"{domain}{path}{query}"
        except Exception as e:
            self.logger.warning(f"URL处理错误: {url} -> {str(e)}")
            return "invalid_" + self._hash_str(str(url))

    def clean_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        original_counts = df['label'].value_counts().to_dict()
        df = df.dropna(subset=['label'])
        self.stats['missing_labels'] = len(df) - df.shape[0]
        label_map = {
            '0': 0, 0: 0, 'false': 0, 'neg': 0,
            '1': 1, 1: 1, 'true': 1, 'pos': 1
        }
        df['label'] = df['label'].apply(
            lambda x: label_map.get(str(x).lower().strip(), 0)
        )
        self.stats['label_cleaning'] = {
            'original': original_counts,
            'cleaned': df['label'].value_counts().to_dict()
        }
        return df

    def train_val_test_split(self,
                             df: pd.DataFrame,
                             test_size: float = 0.2,
                             val_size: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if df['label'].nunique() >= 2:
            train_df, temp_df = train_test_split(
                df,
                test_size=test_size + val_size,
                random_state=42,
                stratify=df['label']
            )
        else:
            train_df, temp_df = train_test_split(
                df,
                test_size=test_size + val_size,
                random_state=42
            )
        val_ratio = val_size / (test_size + val_size)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=1 - val_ratio,
            random_state=42,
            stratify=temp_df['label'] if df['label'].nunique() >= 2 else None
        )
        self.stats['data_split'] = {
            'train': len(train_df),
            'val': len(val_df),
            'test': len(test_df)
        }
        return train_df, val_df, test_df

    def _convert_types(self, obj) -> any:
        if isinstance(obj, (np.integer, pd.Int64Dtype)):
            return int(obj)
        elif isinstance(obj, (np.floating, pd.Float64Dtype)):
            return float(obj)
        elif isinstance(obj, (np.ndarray, pd.Series)):
            return obj.tolist()
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient='records')
        elif isinstance(obj, dict):
            return {k: self._convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_types(x) for x in obj]
        return obj

    def save_stats_report(self, output_dir: str = '.'):
        os.makedirs(output_dir, exist_ok=True)
        report_path = os.path.join(output_dir, 'preprocessing_report.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(self._convert_types(self.stats), f, indent=2, ensure_ascii=False)
        self.logger.info(f"统计报告已保存到: {report_path}")

    def prepare_data(self, df: pd.DataFrame) -> Dict[str, torch.Tensor]:
        df = self.clean_labels(df.copy())
        df = df[~df['url'].isna()]
        self.stats['missing_urls'] = len(df) - df.shape[0]
        input_ids, attention_masks, labels = [], [], []
        for _, row in df.iterrows():
            try:
                text = self.anonymize_url(row['url'])
                if text.startswith("invalid_"):
                    continue
                encoding = self.tokenizer.encode_plus(
                    text,
                    max_length=self.max_len,
                    padding='max_length',
                    truncation=True,
                    return_attention_mask=True,
                    return_tensors='pt',
                    add_special_tokens=True
                )
                input_ids.append(encoding['input_ids'][0])
                attention_masks.append(encoding['attention_mask'][0])
                labels.append(int(row['label']))
            except Exception as e:
                self.logger.warning(f"处理样本失败: {row['url']} -> {str(e)}")
        return {
            'input_ids': torch.stack(input_ids),
            'attention_mask': torch.stack(attention_masks),
            'labels': torch.tensor(labels, dtype=torch.long)
        }

    def run_pipeline(self, input_file: str, output_dir: str, test_size: float = 0.2, val_size: float = 0.1) -> bool:
        if hasattr(self, '_pipeline_executed'):
            self.logger.warning("检测到重复执行，已跳过")
            return False
        self._pipeline_executed = True
        self.logger.info("=== 开始数据预处理 ===")
        try:
            # 1. 加载url_data_unique.csv数据
            df = pd.read_csv('url_data_unique.csv', header=None, names=['url', 'label'])
            self.logger.info(f"成功加载数据，样本数: {len(df)}")
            # 2. 数据划分
            train_df, val_df, test_df = self.train_val_test_split(
                df, test_size=test_size, val_size=val_size
            )
            self.logger.info(f"训练集: {len(train_df)} | 验证集: {len(val_df)} | 测试集: {len(test_df)}")
            # 3. 生成数据集
            os.makedirs(output_dir, exist_ok=True)
            for name, data in [('train', train_df), ('val', val_df), ('test', test_df)]:
                dataset = self.prepare_data(data)
                torch.save(
                    dataset,
                    os.path.join(output_dir, f'{name}_dataset.pt')
                )
                self.logger.debug(f"{name}集已保存: {len(dataset['input_ids'])}条样本")
            # 4. 保存报告和示例
            self.save_stats_report(output_dir)
            self._log_sample(train_df.iloc[0])
            self.logger.info("=== 预处理成功完成 ===")
            return True
        except Exception as e:
            self.logger.error(f"处理失败: {str(e)}", exc_info=True)
            return False

    def _log_sample(self, sample: pd.Series):
        self.logger.info("=== 示例样本 ===")
        self.logger.info(f"原始URL: {sample['url']}")
        self.logger.info(f"脱敏后: {self.anonymize_url(sample['url'])}")
        self.logger.info(f"标签: {sample['label']}")

if __name__ == '__main__':
    if getattr(sys, '_preprocess_ran', False):
        print("[防护机制] 检测到重复执行，已终止", file=sys.stderr)
        sys.exit(1)
    sys._preprocess_ran = True
    config = {
        'input_file': 'url_data_unique.csv',
        'output_dir': './processed_data',
        'bert_model_path': './bert_cache/models--bert-base-uncased/snapshots/abcd1234',
        'max_len': 64,
        'log_level': logging.INFO
    }
    preprocessor = URLPreprocessor(
        bert_model_path=config['bert_model_path'],
        max_len=config['max_len'],
        log_level=config['log_level']
    )
    try:
        # 只处理url_data_unique.csv
        success = preprocessor.run_pipeline(
            input_file='url_data_unique.csv',
            output_dir=config['output_dir']
        )
        sys.exit(0 if success else 1)
    except Exception as e:
        logging.critical(f"主程序异常: {str(e)}", exc_info=True)
        sys.exit(1)