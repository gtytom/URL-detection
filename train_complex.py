import os
import torch
import logging
from logging.handlers import RotatingFileHandler
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from collections import defaultdict
import numpy as np
from datetime import datetime
import sys
import time
import colorlog
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# 日志配置
def setup_logger():
    logger = logging.getLogger('BERT_Complex_Trainer')
    logger.setLevel(logging.INFO)

    log_colors = {
        'DEBUG': 'cyan',
        'INFO': 'green',
        'WARNING': 'yellow',
        'ERROR': 'red',
        'CRITICAL': 'red,bg_white',
    }

    console_handler = colorlog.StreamHandler()
    console_handler.setFormatter(colorlog.ColoredFormatter(
        '%(log_color)s[%(levelname)s]%(reset)s %(asctime)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        log_colors=log_colors
    ))

    file_handler = RotatingFileHandler(
        'training_complex.log',
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding='utf-8'
    )

    formatter = logging.Formatter(
        '[%(levelname)s] %(asctime)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

logger = setup_logger()

class ComplexBERTTrainer:
    def __init__(self, model_path='./bert_cache/models--bert-base-uncased/snapshots/abcd1234', num_labels=2):
        """初始化：增加任务复杂度的训练器"""
        self.device = self._select_device()
        self.model = self._load_model(model_path, num_labels)
        self.metrics = defaultdict(list)
        self.best_val_loss = float('inf')
        logger.info(f"Running on: {self.device} | Model: {model_path}")

    def _select_device(self):
        """自动选择最优设备"""
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")

    def _load_model(self, model_path, num_labels):
        """加载模型并增加dropout"""
        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model path not found: {model_path}")

            start_time = time.time()
            model = BertForSequenceClassification.from_pretrained(
                model_path,
                num_labels=num_labels,
                local_files_only=True,
                hidden_dropout_prob=0.3,  # 增加dropout
                attention_probs_dropout_prob=0.3  # 增加注意力dropout
            ).to(self.device)
            
            # 为分类器添加额外dropout
            if hasattr(model, 'classifier'):
                model.classifier = torch.nn.Sequential(
                    torch.nn.Dropout(0.4),
                    torch.nn.Linear(model.config.hidden_size, model.config.hidden_size),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(0.3),
                    torch.nn.Linear(model.config.hidden_size, num_labels)
                ).to(self.device)
            
            load_time = time.time() - start_time
            logger.info(f"Model loaded in {load_time:.2f}s | Enhanced with dropout")
            return model
        except Exception as e:
            logger.error(f"Load failed: {str(e)}")
            raise

    def load_data(self, data_dir='./augmented_data'):
        """加载增强后的数据"""
        # 优先使用增强数据，如果没有则使用原始数据
        use_augmented = os.path.exists(data_dir)
        if not use_augmented:
            data_dir = './processed_data'
            logger.warning("增强数据不存在，使用原始数据")
        
        datasets = {}

        # 加载训练与验证集
        train_file = os.path.join(data_dir, 'train_dataset_augmented.pt' if use_augmented else 'train_dataset.pt')
        val_file = os.path.join(data_dir, 'val_dataset_augmented.pt' if use_augmented else 'val_dataset.pt')

        missing_paths = [p for p in [train_file, val_file] if not os.path.exists(p)]
        if missing_paths:
            raise FileNotFoundError(f"Missing data files: {missing_paths}")

        for split, file_path in [('train', train_file), ('val', val_file)]:
            data = torch.load(file_path)
            datasets[split] = TensorDataset(
                data['input_ids'],
                data['attention_mask'],
                data['labels']
            )
            logger.info(f"Loaded {split}: {len(datasets[split])} samples from {file_path}")
        
        # 加载测试集：始终从原始数据目录读取
        test_dir = './processed_data'
        test_file = os.path.join(test_dir, 'test_dataset.pt')
        if not os.path.exists(test_file):
            # 如果增强目录下刚好也有，就退而求其次
            alt_test = os.path.join(data_dir, 'test_dataset.pt')
            if os.path.exists(alt_test):
                test_file = alt_test
            else:
                raise FileNotFoundError(f"Missing test data file: {test_file}")
        
        test_data = torch.load(test_file)
        datasets['test'] = TensorDataset(
            test_data['input_ids'],
            test_data['attention_mask'],
            test_data['labels']
        )
        logger.info(f"Loaded test: {len(datasets['test'])} samples from {test_file}")
        
        return datasets

    def train(self, train_data, val_data, batch_size=16, epochs=6, lr=1e-5, patience=3):
        """增强复杂度的训练过程"""
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=batch_size)

        # 更强的正则化
        optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=0.2, eps=1e-8)
        
        # 更复杂的学习率调度
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=len(train_loader) // 2,  # 更长的warmup
            num_training_steps=len(train_loader) * epochs
        )

        early_stop_counter = 0
        
        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            epoch_loss = 0
            progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

            for batch_idx, batch in enumerate(progress):
                batch = tuple(t.to(self.device) for t in batch)
                inputs = {
                    'input_ids': batch[0],
                    'attention_mask': batch[1],
                    'labels': batch[2]
                }

                optimizer.zero_grad()
                outputs = self.model(**inputs)
                loss = outputs.loss
                
                # 添加L2正则化损失
                l2_lambda = 0.01
                l2_reg = torch.tensor(0.).to(self.device)
                for param in self.model.parameters():
                    l2_reg += torch.norm(param)
                loss += l2_lambda * l2_reg
                
                loss.backward()
                
                # 更强的梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                
                optimizer.step()
                scheduler.step()

                epoch_loss += loss.item()
                progress.set_postfix({'loss': f"{loss.item():.4f}"})

            # 验证阶段
            val_metrics = self._validate(val_loader)
            self._log_metrics(epoch + 1, epoch_loss / len(train_loader), val_metrics)

            # 早停机制
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                early_stop_counter = 0
                self.save_model(notes=f"best_epoch{epoch + 1}")
            else:
                early_stop_counter += 1
                if early_stop_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break

    def _validate(self, data_loader):
        """验证过程"""
        self.model.eval()
        val_loss, preds, true_labels = 0, [], []

        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Validating"):
                batch = tuple(t.to(self.device) for t in batch)
                inputs = {
                    'input_ids': batch[0],
                    'attention_mask': batch[1],
                    'labels': batch[2]
                }

                outputs = self.model(**inputs)
                loss = outputs.loss
                val_loss += loss.item()

                logits = outputs.logits.detach().cpu().numpy()
                preds.append(np.argmax(logits, axis=1))
                true_labels.append(inputs['labels'].cpu().numpy())

        preds = np.concatenate(preds)
        true_labels = np.concatenate(true_labels)

        return {
            'loss': val_loss / len(data_loader),
            'accuracy': accuracy_score(true_labels, preds),
            'precision': precision_score(true_labels, preds, zero_division=0),
            'recall': recall_score(true_labels, preds, zero_division=0),
            'f1': f1_score(true_labels, preds, zero_division=0)
        }

    def _log_metrics(self, epoch, train_loss, val_metrics):
        """日志记录"""
        logger.info(f"\n{'=' * 30}")
        logger.info(f"Epoch {epoch} Summary:")
        logger.info(f"Train Loss: {train_loss:.6f}")
        logger.info(f"Val Loss: {val_metrics['loss']:.6f}")
        logger.info(f"Accuracy: {val_metrics['accuracy']:.4f}")
        logger.info(f"Precision: {val_metrics['precision']:.4f}")
        logger.info(f"Recall: {val_metrics['recall']:.4f}")
        logger.info(f"F1 Score: {val_metrics['f1']:.4f}")

        # 保存指标
        self.metrics['epoch'].append(epoch)
        self.metrics['train_loss'].append(train_loss)
        for k, v in val_metrics.items():
            self.metrics[f"val_{k}"].append(v)

    def plot_training_curves(self, output_path: str = 'training_curves_complex.png'):
        """绘制并保存训练曲线：训练损失与验证集的Accuracy/Precision/Recall/F1/Loss"""
        try:
            if not self.metrics.get('epoch'):
                logger.warning("No metrics to plot. Did training run?")
                return

            epochs = self.metrics['epoch']

            plt.figure(figsize=(12, 8))
            sns.set(style='whitegrid')

            # 子图1：损失
            plt.subplot(2, 1, 1)
            plt.plot(epochs, self.metrics['train_loss'], label='Train Loss', marker='o')
            if 'val_loss' in self.metrics:
                plt.plot(epochs, self.metrics['val_loss'], label='Val Loss', marker='o')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training and Validation Loss')
            plt.legend()

            # 子图2：验证集指标
            plt.subplot(2, 1, 2)
            for key, label in [
                ('val_accuracy', 'Val Acc'),
                ('val_precision', 'Val Precision'),
                ('val_recall', 'Val Recall'),
                ('val_f1', 'Val F1'),
            ]:
                if key in self.metrics:
                    plt.plot(epochs, self.metrics[key], label=label, marker='o')
            plt.xlabel('Epoch')
            plt.ylabel('Score')
            plt.title('Validation Metrics')
            plt.legend(loc='lower right')

            plt.tight_layout()
            plt.savefig(output_path, dpi=150)
            plt.close()
            logger.info(f"Training curves saved to: {output_path}")
        except Exception:
            logger.exception("Failed to plot training curves")

    def save_model(self, output_dir='./saved_models_complex', notes=""):
        """保存模型"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_dir = os.path.join(output_dir, f"complex_model_{timestamp}_{notes}")

        os.makedirs(model_dir, exist_ok=True)
        self.model.save_pretrained(model_dir)

        # 保存训练配置
        with open(os.path.join(model_dir, 'training_meta.json'), 'w') as f:
            json.dump({
                'metrics': self.metrics,
                'device': str(self.device),
                'save_time': timestamp,
                'complexity_enhanced': True
            }, f, indent=2)

        logger.info(f"Complex model saved to: {model_dir}")

if __name__ == '__main__':
    try:
        logger.info("===== Complex BERT Training Start =====")
        start_time = time.time()

        trainer = ComplexBERTTrainer()
        datasets = trainer.load_data()

        # 使用增强复杂度的参数
        trainer.train(
            train_data=datasets['train'],
            val_data=datasets['val'],
            batch_size=16,  # 减小batch size增加难度
            epochs=6,       # 增加epochs
            lr=1e-5,       # 降低学习率
            patience=3      # 增加耐心值
        )

        # 绘制并保存训练曲线
        trainer.plot_training_curves(output_path='training_curves_complex.png')

        # 最终测试
        test_metrics = trainer._validate(DataLoader(datasets['test'], batch_size=32))
        logger.info(f"\nTest Results: Acc={test_metrics['accuracy']:.4f}, F1={test_metrics['f1']:.4f}")

        # 保存最终模型
        trainer.save_model(notes="final")

        logger.info(f"Total time: {(time.time() - start_time) / 60:.1f} minutes")
        logger.info("===== Complex Training Completed =====")
    except Exception as e:
        logger.exception("Fatal Error in Complex Training!")
        sys.exit(1)
