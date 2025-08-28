import torch
import numpy as np
import random
from transformers import BertTokenizer
import os

class DataAugmentor:
    def __init__(self, tokenizer_path='./bert_cache/models--bert-base-uncased/snapshots/abcd1234'):
        """数据增强器，用于增加任务复杂度"""
        self.tokenizer = BertTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        self.special_tokens = [
            self.tokenizer.pad_token_id,
            self.tokenizer.unk_token_id,
            self.tokenizer.sep_token_id,
            self.tokenizer.cls_token_id
        ]
    
    def add_noise_to_input_ids(self, input_ids, attention_mask, noise_ratio=0.1):
        """向输入ID添加噪声"""
        noisy_input_ids = input_ids.clone()
        seq_length = input_ids.shape[1]
        noise_count = int(seq_length * noise_ratio)
        if noise_count == 0:
            return noisy_input_ids
        # 只对有效token添加噪声
        valid_positions = [pos for pos in range(seq_length) if attention_mask[0, pos] == 1]
        if len(valid_positions) == 0:
            return noisy_input_ids
        noise_positions = random.sample(valid_positions, min(noise_count, len(valid_positions)))
        for pos in noise_positions:
            # 随机替换为其他token ID（不替换为特殊token）
            while True:
                random_token_id = random.randint(0, self.tokenizer.vocab_size - 1)
                if random_token_id not in self.special_tokens:
                    break
            noisy_input_ids[0, pos] = random_token_id
        return noisy_input_ids

    def truncate_sequences(self, input_ids, attention_mask, max_length=32):
        """截断序列长度，增加任务难度"""
        if input_ids.shape[1] <= max_length:
            return input_ids, attention_mask
        keep_start = max_length // 2
        keep_end = max_length - keep_start
        truncated_input_ids = torch.cat([
            input_ids[:, :keep_start],
            input_ids[:, -keep_end:]
        ], dim=1)
        truncated_attention_mask = torch.cat([
            attention_mask[:, :keep_start],
            attention_mask[:, -keep_end:]
        ], dim=1)
        return truncated_input_ids, truncated_attention_mask

    def add_masking(self, input_ids, attention_mask, mask_ratio=0.15):
        """添加随机掩码，类似BERT预训练"""
        masked_input_ids = input_ids.clone()
        seq_length = input_ids.shape[1]
        mask_count = int(seq_length * mask_ratio)
        if mask_count == 0:
            return masked_input_ids
        valid_positions = [pos for pos in range(seq_length) if attention_mask[0, pos] == 1]
        if len(valid_positions) == 0:
            return masked_input_ids
        mask_positions = random.sample(valid_positions, min(mask_count, len(valid_positions)))
        for pos in mask_positions:
            masked_input_ids[0, pos] = self.tokenizer.mask_token_id
        return masked_input_ids

    def augment_dataset(self, data_path, output_path, augmentation_factor=2):
        """增强整个数据集"""
        print(f"开始数据增强: {data_path}")
        # 加载原始数据
        original_data = torch.load(data_path)
        input_ids = original_data['input_ids']
        attention_mask = original_data['attention_mask']
        labels = original_data['labels']
        # 创建增强后的数据
        augmented_input_ids = [input_ids]
        augmented_attention_mask = [attention_mask]
        augmented_labels = [labels]
        # 生成增强数据
        for i in range(augmentation_factor - 1):
            print(f"生成第 {i+1} 批增强数据...")
            batch_input_ids = []
            batch_attention_mask = []
            batch_labels = []
            for j in range(len(input_ids)):
                method = random.choice(['noise', 'truncate', 'mask', 'combined'])
                if method == 'noise':
                    noisy_ids = self.add_noise_to_input_ids(
                        input_ids[j:j+1],
                        attention_mask[j:j+1],
                        noise_ratio=0.15
                    )
                    batch_input_ids.append(noisy_ids[0])
                    batch_attention_mask.append(attention_mask[j])
                elif method == 'truncate':
                    truncated_ids, truncated_mask = self.truncate_sequences(
                        input_ids[j:j+1],
                        attention_mask[j:j+1],
                        max_length=random.randint(24, 48)
                    )
                    batch_input_ids.append(truncated_ids[0])
                    batch_attention_mask.append(truncated_mask[0])
                elif method == 'mask':
                    masked_ids = self.add_masking(
                        input_ids[j:j+1],
                        attention_mask[j:j+1],
                        mask_ratio=0.2
                    )
                    batch_input_ids.append(masked_ids[0])
                    batch_attention_mask.append(attention_mask[j])
                else:  # combined
                    temp_ids = input_ids[j:j+1].clone()
                    temp_mask = attention_mask[j:j+1].clone()
                    temp_ids, temp_mask = self.truncate_sequences(
                        temp_ids, temp_mask, max_length=random.randint(28, 44)
                    )
                    temp_ids = self.add_noise_to_input_ids(
                        temp_ids, temp_mask, noise_ratio=0.1
                    )
                    batch_input_ids.append(temp_ids[0])
                    batch_attention_mask.append(temp_mask[0])
                batch_labels.append(labels[j])
            batch_input_ids = torch.stack(batch_input_ids, dim=0)
            batch_attention_mask = torch.stack(batch_attention_mask, dim=0)
            batch_labels = torch.stack(batch_labels, dim=0)
            augmented_input_ids.append(batch_input_ids)
            augmented_attention_mask.append(batch_attention_mask)
            augmented_labels.append(batch_labels)
        # 合并所有数据
        final_input_ids = torch.cat(augmented_input_ids, dim=0)
        final_attention_mask = torch.cat(augmented_attention_mask, dim=0)
        final_labels = torch.cat(augmented_labels, dim=0)
        # 保存增强后的数据
        augmented_data = {
            'input_ids': final_input_ids,
            'attention_mask': final_attention_mask,
            'labels': final_labels
        }
        torch.save(augmented_data, output_path)
        print(f"数据增强完成!")
        print(f"原始数据: {len(input_ids)} 样本")
        print(f"增强后: {len(final_input_ids)} 样本")
        print(f"增强倍数: {augmentation_factor}x")
        return augmented_data

def main():
    """主函数：增强所有数据集"""
    augmentor = DataAugmentor()
    # 设置随机种子确保可重复性
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    # 创建输出目录
    os.makedirs('./augmented_data', exist_ok=True)
    # 增强训练集
    print("=" * 50)
    print("增强训练集...")
    augmentor.augment_dataset(
        './processed_data/train_dataset.pt',
        './augmented_data/train_dataset_augmented.pt',
        augmentation_factor=2
    )
    # 增强验证集
    print("\n" + "=" * 50)
    print("增强验证集...")
    augmentor.augment_dataset(
        './processed_data/val_dataset.pt',
        './augmented_data/val_dataset_augmented.pt',
        augmentation_factor=2
    )
    print("\n" + "=" * 50)
    print("所有数据集增强完成！")
    print("增强后的数据保存在: ./augmented_data/")

if __name__ == "__main__":
    main()