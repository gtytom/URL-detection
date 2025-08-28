import torch
import numpy as np
import random
import os

class DataAugmentor:
    def __init__(self):
        """数据增强器，用于增加任务复杂度"""
        # 移除tokenizer依赖，直接使用BERT的token ID
        self.mask_token_id = 103  # [MASK] token ID
        self.pad_token_id = 0     # [PAD] token ID
        self.unk_token_id = 100   # [UNK] token ID
        self.cls_token_id = 101   # [CLS] token ID
        self.sep_token_id = 102   # [SEP] token ID
        self.special_tokens = [self.pad_token_id, self.unk_token_id, self.sep_token_id, self.cls_token_id]
        self.vocab_size = 30522   # BERT base vocabulary size
        
        print("数据增强器初始化完成")
    
    def add_noise_to_input_ids(self, input_ids, attention_mask, noise_ratio=0.1):
        """向输入ID添加噪声"""
        try:
            noisy_input_ids = input_ids.clone()
            seq_length = input_ids.shape[1]
            noise_count = int(seq_length * noise_ratio)
            
            if noise_count == 0:
                return noisy_input_ids
                
            # 只对有效token添加噪声
            valid_positions = [pos for pos in range(seq_length) if attention_mask[0, pos] == 1]
            if len(valid_positions) == 0:
                return noisy_input_ids
                
            # 确保噪声数量不超过有效位置数量
            actual_noise_count = min(noise_count, len(valid_positions))
            noise_positions = random.sample(valid_positions, actual_noise_count)
            
            for pos in noise_positions:
                # 随机替换为其他token ID（不替换为特殊token）
                attempts = 0
                while attempts < 10:  # 限制尝试次数
                    random_token_id = random.randint(0, self.vocab_size - 1)
                    if random_token_id not in self.special_tokens:
                        noisy_input_ids[0, pos] = random_token_id
                        break
                    attempts += 1
                    
            return noisy_input_ids
            
        except Exception as e:
            print(f"添加噪声时出错: {e}")
            return input_ids

    def truncate_sequences(self, input_ids, attention_mask, max_length=32):
        """截断序列长度，增加任务难度"""
        try:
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
            
        except Exception as e:
            print(f"截断序列时出错: {e}")
            return input_ids, attention_mask

    def add_masking(self, input_ids, attention_mask, mask_ratio=0.15):
        """添加随机掩码，类似BERT预训练"""
        try:
            masked_input_ids = input_ids.clone()
            seq_length = input_ids.shape[1]
            mask_count = int(seq_length * mask_ratio)
            
            if mask_count == 0:
                return masked_input_ids
                
            valid_positions = [pos for pos in range(seq_length) if attention_mask[0, pos] == 1]
            if len(valid_positions) == 0:
                return masked_input_ids
                
            # 确保掩码数量不超过有效位置数量
            actual_mask_count = min(mask_count, len(valid_positions))
            mask_positions = random.sample(valid_positions, actual_mask_count)
            
            for pos in mask_positions:
                masked_input_ids[0, pos] = self.mask_token_id
                
            return masked_input_ids
            
        except Exception as e:
            print(f"添加掩码时出错: {e}")
            return input_ids

    def augment_dataset(self, data_path, output_path, augmentation_factor=2):
        """增强整个数据集"""
        try:
            print(f"开始数据增强: {data_path}")
            
            # 检查文件是否存在
            if not os.path.exists(data_path):
                print(f"错误: 数据文件不存在: {data_path}")
                return None
                
            # 加载原始数据
            print("加载原始数据...")
            original_data = torch.load(data_path)
            
            # 检查数据格式
            required_keys = ['input_ids', 'attention_mask', 'labels']
            for key in required_keys:
                if key not in original_data:
                    print(f"错误: 数据文件缺少必要的键: {key}")
                    return None
            
            input_ids = original_data['input_ids']
            attention_mask = original_data['attention_mask']
            labels = original_data['labels']
            
            print(f"原始数据形状: input_ids={input_ids.shape}, attention_mask={attention_mask.shape}, labels={labels.shape}")
            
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
                    # 随机选择增强方法
                    method = random.choice(['noise', 'truncate', 'mask', 'combined'])
                    
                    try:
                        if method == 'noise':
                            # 添加噪声
                            noisy_ids = self.add_noise_to_input_ids(
                                input_ids[j:j+1],
                                attention_mask[j:j+1],
                                noise_ratio=0.2
                            )
                            batch_input_ids.append(noisy_ids[0])
                            batch_attention_mask.append(attention_mask[j])
                            
                        elif method == 'truncate':
                            # 截断序列
                            truncated_ids, truncated_mask = self.truncate_sequences(
                                input_ids[j:j+1],
                                attention_mask[j:j+1],
                                max_length=random.randint(20, 40)
                            )
                            batch_input_ids.append(truncated_ids[0])
                            batch_attention_mask.append(truncated_mask[0])
                            
                        elif method == 'mask':
                            # 添加掩码
                            masked_ids = self.add_masking(
                                input_ids[j:j+1],
                                attention_mask[j:j+1],
                                mask_ratio=0.25
                            )
                            batch_input_ids.append(masked_ids[0])
                            batch_attention_mask.append(attention_mask[j])
                            
                        else:  # combined
                            # 组合多种方法
                            temp_ids = input_ids[j:j+1].clone()
                            temp_mask = attention_mask[j:j+1].clone()
                            
                            # 先截断
                            temp_ids, temp_mask = self.truncate_sequences(
                                temp_ids, temp_mask, max_length=random.randint(20, 40)
                            )
                            
                            # 再添加噪声
                            temp_ids = self.add_noise_to_input_ids(
                                temp_ids, temp_mask, noise_ratio=0.2
                            )
                            
                            batch_input_ids.append(temp_ids[0])
                            batch_attention_mask.append(temp_mask[0])
                            
                        batch_labels.append(labels[j])
                        
                    except Exception as e:
                        print(f"处理样本 {j} 时出错: {e}")
                        # 如果出错，使用原始数据
                        batch_input_ids.append(input_ids[j])
                        batch_attention_mask.append(attention_mask[j])
                        batch_labels.append(labels[j])
                
                # 转换为tensor
                try:
                    batch_input_ids = torch.stack(batch_input_ids, dim=0)
                    batch_attention_mask = torch.stack(batch_attention_mask, dim=0)
                    batch_labels = torch.stack(batch_labels, dim=0)
                    
                    augmented_input_ids.append(batch_input_ids)
                    augmented_attention_mask.append(batch_attention_mask)
                    augmented_labels.append(batch_labels)
                    
                except Exception as e:
                    print(f"转换tensor时出错: {e}")
                    continue
            
            # 合并所有数据
            print("合并增强数据...")
            try:
                final_input_ids = torch.cat(augmented_input_ids, dim=0)
                final_attention_mask = torch.cat(augmented_attention_mask, dim=0)
                final_labels = torch.cat(augmented_labels, dim=0)
                
                # 保存增强后的数据
                augmented_data = {
                    'input_ids': final_input_ids,
                    'attention_mask': final_attention_mask,
                    'labels': final_labels
                }
                
                # 确保输出目录存在
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                
                torch.save(augmented_data, output_path)
                
                print(f"数据增强完成!")
                print(f"原始数据: {len(input_ids)} 样本")
                print(f"增强后: {len(final_input_ids)} 样本")
                print(f"增强倍数: {augmentation_factor}x")
                print(f"最终形状: input_ids={final_input_ids.shape}, attention_mask={final_attention_mask.shape}, labels={final_labels.shape}")
                
                return augmented_data
                
            except Exception as e:
                print(f"保存数据时出错: {e}")
                return None
                
        except Exception as e:
            print(f"数据增强过程中出错: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """主函数：增强所有数据集"""
    try:
        print("=" * 60)
        print("数据增强工具启动")
        print("=" * 60)
        
        # 设置随机种子确保可重复性
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        
        # 创建增强器
        augmentor = DataAugmentor()
        
        # 检查原始数据目录
        if not os.path.exists('./processed_data'):
            print("错误: 找不到 ./processed_data 目录")
            print("请确保数据文件存在于正确位置")
            return
        
        # 增强训练集
        print("\n" + "=" * 50)
        print("增强训练集...")
        train_result = augmentor.augment_dataset(
            './processed_data/train_dataset.pt',
            './augmented_data/train_dataset_augmented.pt',
            augmentation_factor=3
        )
        
        if train_result is None:
            print("训练集增强失败，停止处理")
            return
        
        # 增强验证集
        print("\n" + "=" * 50)
        print("增强验证集...")
        val_result = augmentor.augment_dataset(
            './processed_data/val_dataset.pt',
            './augmented_data/val_dataset_augmented.pt',
            augmentation_factor=3
        )
        
        if val_result is None:
            print("验证集增强失败")
            return
        
        print("\n" + "=" * 60)
        print("所有数据集增强完成！")
        print("增强后的数据保存在: ./augmented_data/")
        print("=" * 60)
        
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
