import torch
import numpy as np
import os
from collections import Counter

def analyze_data_quality():
    """分析数据质量，找出100%准确率的可能原因"""
    print("=" * 60)
    print("数据质量诊断工具")
    print("=" * 60)
    
    # 检查数据文件
    data_dir = './processed_data'
    if not os.path.exists(data_dir):
        print(f"❌ 数据目录不存在: {data_dir}")
        return
    
    # 加载数据
    try:
        print("\n📊 加载数据集...")
        train_data = torch.load(os.path.join(data_dir, 'train_dataset.pt'))
        val_data = torch.load(os.path.join(data_dir, 'val_dataset.pt'))
        test_data = torch.load(os.path.join(data_dir, 'test_dataset.pt'))
        print("✅ 数据加载成功")
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return
    
    # 分析标签分布
    print("\n🏷️  标签分布分析:")
    for name, data in [("训练集", train_data), ("验证集", val_data), ("测试集", test_data)]:
        labels = data['labels'].numpy()
        unique, counts = np.unique(labels, return_counts=True)
        print(f"  {name}: {dict(zip(unique, counts))}")
        print(f"    样本总数: {len(labels)}")
        print(f"    标签平衡比: {min(counts)/max(counts):.3f}")
    
    # 检查数据泄露
    print("\n🔍 数据泄露检查:")
    train_labels = train_data['labels'].numpy()
    val_labels = val_data['labels'].numpy()
    
    # 检查标签分布是否一致
    train_dist = Counter(train_labels)
    val_dist = Counter(val_labels)
    
    if train_dist == val_dist:
        print("⚠️  警告: 训练集和验证集标签分布完全一致！")
        print("   这可能表明数据分割有问题")
    
    # 检查样本重复
    print("\n🔄 样本重复检查:")
    train_inputs = train_data['input_ids']
    val_inputs = val_data['input_ids']
    
    # 检查前100个验证样本是否在训练集中
    overlap_count = 0
    for i in range(min(100, len(val_inputs))):
        val_sample = val_inputs[i]
        for j in range(min(1000, len(train_inputs))):
            if torch.equal(val_sample, train_inputs[j]):
                overlap_count += 1
                break
    
    if overlap_count > 0:
        print(f"🚨 发现数据泄露: {overlap_count} 个验证样本在训练集中重复！")
    else:
        print("✅ 未发现明显的样本重复")
    
    # 分析输入特征
    print("\n📝 输入特征分析:")
    for name, data in [("训练集", train_data), ("验证集", val_data)]:
        input_ids = data['input_ids']
        attention_mask = data['attention_mask']
        
        print(f"  {name}:")
        print(f"    输入形状: {input_ids.shape}")
        print(f"    最大序列长度: {input_ids.shape[1]}")
        print(f"    平均序列长度: {attention_mask.sum(dim=1).float().mean():.1f}")
        
        # 检查序列多样性
        unique_sequences = set()
        for i in range(min(1000, len(input_ids))):
            seq_hash = hash(input_ids[i].numpy().tobytes())
            unique_sequences.add(seq_hash)
        
        print(f"    唯一序列数(前1000): {len(unique_sequences)}/1000")
        if len(unique_sequences) < 1000:
            print(f"    ⚠️  {name}可能包含重复序列")
    
    # 检查任务难度
    print("\n🎯 任务难度分析:")
    train_size = len(train_data['labels'])
    val_size = len(val_data['labels'])
    
    print(f"  训练样本数: {train_size}")
    print(f"  验证样本数: {val_size}")
    print(f"  训练/验证比例: {train_size/val_size:.1f}")
    
    if train_size < 1000:
        print("  ⚠️  训练集样本较少，容易过拟合")
    
    if val_size < 100:
        print("  ⚠️  验证集样本较少，指标可能不可靠")
    
    # 检查标签是否过于简单
    print("\n🧠 标签复杂度分析:")
    for name, data in [("训练集", train_data), ("验证集", val_data)]:
        labels = data['labels'].numpy()
        
        # 检查是否有模式
        if len(labels) > 10:
            # 检查前10个标签是否有模式
            pattern = labels[:10]
            print(f"  {name}前10个标签: {pattern}")
            
            # 检查是否所有标签都相同
            if len(np.unique(pattern)) == 1:
                print(f"    ⚠️  {name}前10个标签都相同: {pattern[0]}")
    
    print("\n" + "=" * 60)
    print("诊断完成！请根据上述信息分析问题")
    print("=" * 60)

if __name__ == "__main__":
    analyze_data_quality()
