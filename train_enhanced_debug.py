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

# 日志配置优化
def setup_logger():
    logger = logging.getLogger('BERT_Trainer')
    logger.setLevel(logging.INFO)

    log_colors = {
        'DEBUG': 'cyan',
        'INFO': 'green',
        'WARNING': 'yellow',
        'ERROR': 'red',
        'CRITICAL': 'red,bg_white',
    }

    # 控制台处理器（带颜色）
    console_handler = colorlog.StreamHandler()
    console_handler.setFormatter(colorlog.ColoredFormatter(
        '%(log_color)s[%(levelname)s]%(reset)s %(asctime)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        log_colors=log_colors
    ))

    # 文件处理器（带压缩备份）
    file_handler = RotatingFileHandler(
        'training_debug.log',
        maxBytes=10 * 1024 * 1024,  # 10MB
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

class BERTTrainer:
    def __init__(self, model_path='./bert_cache/models--bert-base-uncased/snapshots/abcd1234', num_labels=2):
        """初始化优化：添加设备自动选择策略"""
        self.device = self._select_device()
        self.model = self._load_model(model_path, num_labels)
        self.metrics = defaultdict(list)
        self.best_val_loss = float('inf')
        logger.info(f"Running on: {self.device} | Model: {model_path}")

    def _select_device(self):
        """自动选择最优设备"""
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():  # Apple Silicon支持
            return torch.device("mps")
        else:
            return torch.device("cpu")

    def _load_model(self, model_path, num_labels):
        """模型加载优化：添加缓存检查"""
        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model path not found: {model_path}")

            start_time = time.time()
            model = BertForSequenceClassification.from_pretrained(
                model_path,
                num_labels=num_labels,
                local_files_only=True
            ).to(self.device)
            load_time = time.time() - start_time

            logger.info(f"Model loaded in {load_time:.2f}s | Layers: {len(list(model.parameters()))}")
            return model
        except Exception as e:
            logger.error(f"Load failed: {str(e)}")
            raise

    def load_data(self, data_dir='./processed_data'):
        """数据加载优化：添加完整性校验和数据分析"""
        required_files = {
            'train': 'train_dataset.pt',
            'val': 'val_dataset.pt',
            'test': 'test_dataset.pt'
        }

        missing = [k for k, v in required_files.items() if not os.path.exists(os.path.join(data_dir, v))]
        if missing:
            raise FileNotFoundError(f"Missing data files: {missing}")

        datasets = {}
        for split, file in required_files.items():
            data = torch.load(os.path.join(data_dir, file))
            datasets[split] = TensorDataset(
                data['input_ids'],
                data['attention_mask'],
                data['labels']
            )
            logger.info(f"Loaded {split}: {len(datasets[split])} samples")
            
            # 添加数据分析
            self._analyze_dataset(data, split)
        
        # 检查数据泄露
        self._check_data_leakage(datasets)
        
        return datasets

    def _analyze_dataset(self, data, split_name):
        """分析数据集特征"""
        labels = data['labels'].numpy()
        unique_labels, counts = np.unique(labels, return_counts=True)
        
        logger.info(f"\n{'-'*20} {split_name.upper()} Dataset Analysis {'-'*20}")
        logger.info(f"Total samples: {len(labels)}")
        logger.info(f"Label distribution: {dict(zip(unique_labels, counts))}")
        logger.info(f"Label balance ratio: {min(counts)/max(counts):.3f}")
        
        # 检查输入特征
        input_ids = data['input_ids']
        attention_mask = data['attention_mask']
        
        logger.info(f"Input shape: {input_ids.shape}")
        logger.info(f"Max sequence length: {input_ids.shape[1]}")
        logger.info(f"Average sequence length: {attention_mask.sum(dim=1).float().mean():.1f}")
        
        # 检查是否有重复样本
        unique_sequences = set()
        for i in range(min(1000, len(input_ids))):  # 只检查前1000个样本
            seq_hash = hash(input_ids[i].numpy().tobytes())
            unique_sequences.add(seq_hash)
        
        logger.info(f"Unique sequences (first 1000): {len(unique_sequences)}/1000")
        
        if len(unique_sequences) < 1000:
            logger.warning(f"⚠️  {split_name} dataset may contain duplicate sequences!")

    def _check_data_leakage(self, datasets):
        """检查训练集和验证集之间是否存在数据泄露"""
        logger.info(f"\n{'='*50}")
        logger.info("CHECKING FOR DATA LEAKAGE")
        logger.info(f"{'='*50}")
        
        # 检查标签分布是否一致
        train_labels = datasets['train'].tensors[2].numpy()
        val_labels = datasets['val'].tensors[2].numpy()
        
        train_unique, train_counts = np.unique(train_labels, return_counts=True)
        val_unique, val_counts = np.unique(val_labels, return_counts=True)
        
        logger.info(f"Train label distribution: {dict(zip(train_unique, train_counts))}")
        logger.info(f"Val label distribution: {dict(zip(val_unique, val_counts))}")
        
        # 检查是否有完全相同的样本
        sample_overlap = 0
        for i in range(min(100, len(datasets['val'])):  # 检查验证集前100个样本
            val_sample = datasets['val'][i]
            for j in range(min(1000, len(datasets['train'])):  # 与训练集前1000个样本比较
                train_sample = datasets['train'][j]
                if (val_sample[0].equal(train_sample[0]) and 
                    val_sample[1].equal(train_sample[1]) and 
                    val_sample[2].equal(train_sample[2])):
                    sample_overlap += 1
                    break
        
        if sample_overlap > 0:
            logger.error(f"🚨 DATA LEAKAGE DETECTED! {sample_overlap} validation samples found in training set!")
        else:
            logger.info("✅ No obvious data leakage detected in sample comparison")
        
        logger.info(f"{'='*50}\n")

    def perform_data_quality_check(self):
        """执行详细的数据质量检查"""
        logger.info(f"\n{'='*60}")
        logger.info("PERFORMING DETAILED DATA QUALITY CHECK")
        logger.info(f"{'='*60}")
        
        # 检查模型复杂度
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        logger.info(f"Model Complexity Analysis:")
        logger.info(f"  Total parameters: {total_params:,}")
        logger.info(f"  Trainable parameters: {trainable_params:,}")
        logger.info(f"  Model size: {total_params * 4 / (1024**2):.1f} MB")
        
        # 检查数据复杂度
        if hasattr(self, 'datasets'):
            train_size = len(self.datasets['train'])
            val_size = len(self.datasets['val'])
            
            logger.info(f"\nData Complexity Analysis:")
            logger.info(f"  Training samples: {train_size:,}")
            logger.info(f"  Validation samples: {val_size:,}")
            logger.info(f"  Train/Val ratio: {train_size/val_size:.1f}")
            
            # 如果训练样本太少，模型可能过拟合
            if train_size < 1000:
                logger.warning("⚠️  Training set is very small, high risk of overfitting!")
            
            # 如果验证集太小，指标可能不可靠
            if val_size < 100:
                logger.warning("⚠️  Validation set is very small, metrics may be unreliable!")
        
        logger.info(f"{'='*60}\n")

    def train(self, train_data, val_data, batch_size=32, epochs=4, lr=2e-5, patience=2):
        """训练过程优化：添加早停和进度条"""
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=batch_size * 2)

        optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=len(train_loader) // 3,
            num_training_steps=len(train_loader) * epochs
        )

        early_stop_counter = 0
        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            epoch_loss = 0
            progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

            for batch in progress:
                batch = tuple(t.to(self.device) for t in batch)
                inputs = {
                    'input_ids': batch[0],
                    'attention_mask': batch[1],
                    'labels': batch[2]
                }

                optimizer.zero_grad()
                outputs = self.model(**inputs)
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                epoch_loss += loss.item()
                progress.set_postfix({'loss': f"{loss.item():.4f}"})

            # 验证阶段
            val_metrics, val_preds, val_true_labels = self._validate(val_loader, return_predictions=True)
            self._log_metrics(epoch + 1, epoch_loss / len(train_loader), val_metrics)

            # 生成并保存验证集混淆矩阵
            cm_save_path = f"./confusion_matrices/val_epoch_{epoch + 1}_cm.png"
            self.plot_confusion_matrix(
                val_true_labels, val_preds, 
                labels=["Negative", "Positive"], 
                title="Validation Confusion Matrix", 
                save_path=cm_save_path, 
                epoch=epoch + 1
            )

            # 早停机制
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                early_stop_counter = 0
                self.save_model(notes=f"best_epoch{epoch + 1}")
                
                # 保存最佳epoch的混淆矩阵
                best_cm_path = f"./confusion_matrices/best_epoch_{epoch + 1}_cm.png"
                self.plot_confusion_matrix(
                    val_true_labels, val_preds, 
                    labels=["Negative", "Positive"], 
                    title="Best Model Confusion Matrix", 
                    save_path=best_cm_path, 
                    epoch=f"Best {epoch + 1}"
                )
            else:
                early_stop_counter += 1
                if early_stop_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break

    def _log_metrics(self, epoch, train_loss, val_metrics):
        """日志记录优化"""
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

    def plot_confusion_matrix(self, y_true, y_pred, labels=None, title="Confusion Matrix", 
                            save_path=None, epoch=None):
        """绘制并保存混淆矩阵"""
        try:
            # 计算混淆矩阵
            cm = confusion_matrix(y_true, y_pred)
            
            # 设置图形样式
            plt.figure(figsize=(8, 6))
            sns.set_style("whitegrid")
            
            # 创建热力图
            ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                           xticklabels=labels, yticklabels=labels,
                           cbar_kws={'label': 'Count'})
            
            # 设置标题和标签
            if epoch:
                title = f"{title} - Epoch {epoch}"
            plt.title(title, fontsize=16, fontweight='bold', pad=20)
            plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
            plt.ylabel('True Label', fontsize=12, fontweight='bold')
            
            # 调整布局
            plt.tight_layout()
            
            # 保存图片
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Confusion matrix saved to: {save_path}")
            
            # 显示图片
            plt.show()
            
            # 计算详细指标
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            logger.info(f"Confusion Matrix Details:")
            logger.info(f"True Negatives: {tn}, False Positives: {fp}")
            logger.info(f"False Negatives: {fn}, True Positives: {tp}")
            logger.info(f"Specificity: {specificity:.4f}, Sensitivity: {sensitivity:.4f}")
            
            return cm
            
        except Exception as e:
            logger.error(f"Error plotting confusion matrix: {str(e)}")
            return None

    def plot_training_curves(self, save_path=None):
        """绘制训练曲线图"""
        try:
            if not self.metrics or len(self.metrics['epoch']) == 0:
                logger.warning("No training metrics available for plotting")
                return
            
            # 创建子图
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Training Progress Visualization', fontsize=16, fontweight='bold')
            
            # 损失曲线
            ax1.plot(self.metrics['epoch'], self.metrics['train_loss'], 'b-', label='Train Loss', linewidth=2)
            ax1.plot(self.metrics['epoch'], self.metrics['val_loss'], 'r-', label='Val Loss', linewidth=2)
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('Training and Validation Loss')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 准确率曲线
            ax2.plot(self.metrics['epoch'], self.metrics['val_accuracy'], 'g-', label='Accuracy', linewidth=2)
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy')
            ax2.set_title('Validation Accuracy')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # F1分数曲线
            ax3.plot(self.metrics['epoch'], self.metrics['val_f1'], 'm-', label='F1 Score', linewidth=2)
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('F1 Score')
            ax3.set_title('Validation F1 Score')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 精确率和召回率曲线
            ax4.plot(self.metrics['epoch'], self.metrics['val_precision'], 'c-', label='Precision', linewidth=2)
            ax4.plot(self.metrics['epoch'], self.metrics['val_recall'], 'y-', label='Recall', linewidth=2)
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Score')
            ax4.set_title('Precision and Recall')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # 保存图片
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Training curves saved to: {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting training curves: {str(e)}")

    def _validate(self, data_loader, return_predictions=False):
        """验证过程优化：完整指标计算，支持返回预测结果用于混淆矩阵"""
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

        # 添加预测分布分析
        pred_unique, pred_counts = np.unique(preds, return_counts=True)
        true_unique, true_counts = np.unique(true_labels, return_counts=True)
        
        logger.info(f"Prediction distribution: {dict(zip(pred_unique, pred_counts))}")
        logger.info(f"True label distribution: {dict(zip(true_unique, true_counts))}")

        metrics = {
            'loss': val_loss / len(data_loader),
            'accuracy': accuracy_score(true_labels, preds),
            'precision': precision_score(true_labels, preds, zero_division=0),
            'recall': recall_score(true_labels, preds, zero_division=0),
            'f1': f1_score(true_labels, preds, zero_division=0)
        }
        
        if return_predictions:
            return metrics, preds, true_labels
        return metrics

    def save_model(self, output_dir='./saved_models', notes=""):
        """模型保存优化：添加元信息"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_dir = os.path.join(output_dir, f"model_{timestamp}_{notes}")

        os.makedirs(model_dir, exist_ok=True)
        self.model.save_pretrained(model_dir)

        # 保存训练配置
        with open(os.path.join(model_dir, 'training_meta.json'), 'w') as f:
            json.dump({
                'metrics': self.metrics,
                'device': str(self.device),
                'save_time': timestamp
            }, f, indent=2)

        logger.info(f"Model saved to: {model_dir}")

if __name__ == '__main__':
    try:
        logger.info("===== BERT Training Start (DEBUG MODE) =====")
        start_time = time.time()

        trainer = BERTTrainer()
        datasets = trainer.load_data()
        
        # 保存数据集引用用于质量检查
        trainer.datasets = datasets
        
        # 执行数据质量检查
        trainer.perform_data_quality_check()

        trainer.train(
            train_data=datasets['train'],
            val_data=datasets['val'],
            batch_size=64,  # 增大batch size
            epochs=10,  # 设置更大epochs，依赖早停
            lr=3e-5  # 调整学习率
        )

        # 最终测试
        test_metrics, test_preds, test_true_labels = trainer._validate(DataLoader(datasets['test'], batch_size=128), return_predictions=True)
        logger.info(f"\nTest Results: Acc={test_metrics['accuracy']:.4f}, F1={test_metrics['f1']:.4f}")

        # 保存最终模型
        trainer.save_model(notes="final")

        # 绘制并保存混淆矩阵
        trainer.plot_confusion_matrix(test_true_labels, test_preds, labels=["Negative", "Positive"], title="Test Confusion Matrix", save_path="test_confusion_matrix.png", epoch=10)

        # 绘制训练曲线图
        trainer.plot_training_curves(save_path="training_curves.png")

        logger.info(f"Total time: {(time.time() - start_time) / 60:.1f} minutes")
        logger.info("===== Training Completed =====")
    except Exception as e:
        logger.exception("Fatal Error in Training!")
        sys.exit(1)
