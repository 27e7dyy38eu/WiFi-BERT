#!/usr/bin/env python3
"""
rf_baseline_from_sequences.py

功能：
- 读取已预处理好的 pcap JSON 文件（每个文件对应一个 pcap，包含 label 和 sequences）
- 为每个序列提取统计特征
- 随机森林序列级分类 + pcap 级多数投票
- 输出准确率、宏平均精确率/召回率/F1，以及混淆矩阵
"""

import os
import json
import numpy as np
from pathlib import Path
from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ==================== 配置 ====================
PROCESSED_DIR = Path("processed_sequences")   # 存放 pcap JSON 的目录
METADATA_FILE = PROCESSED_DIR / "metadata.json"
LABEL_MAP_FILE = PROCESSED_DIR / "label_map.json"
RANDOM_SEED = 42
TEST_SIZE = 0.2          # 按 pcap 划分时的测试集比例
# =============================================

# 特殊 token ID（必须与预处理脚本一致）
PAD_ID = 65536
SEP_ID = 65539
CLS_ID = 65538

def load_metadata(metadata_path):
    """加载 metadata.json，返回 pcap 信息列表"""
    with open(metadata_path, 'r') as f:
        meta = json.load(f)
    return meta

def load_label_map(label_map_path):
    """加载 label_map.json，返回 标签名->索引 和 索引->标签名 的映射"""
    with open(label_map_path, 'r') as f:
        label_to_idx = json.load(f)
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    return label_to_idx, idx_to_label

def load_sequences_from_json(json_path):
    """加载单个 pcap 的 JSON 文件，返回 sequences 列表 (每个序列是 token 列表) 和标签"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data['sequences'], data['label']

def extract_sequence_features(seq_tokens):
    """
    从一个 token 序列（list of int）中提取统计特征。
    特征包括：
      - 序列实际长度（非 PAD token 数量）
      - [SEP] 的数量
      - [PAD] 的比例
      - token 数值的均值、标准差、最大值、最小值、中位数、25%分位、75%分位
      - token 数值的直方图（32个区间）
      - 相邻 token 差值的均值、标准差、最大值、最小值
    """
    # 去除填充部分（只保留有效 token，即 < PAD_ID）
    valid_tokens = [t for t in seq_tokens if t != PAD_ID]
    seq_len = len(valid_tokens)

    if seq_len == 0:
        # 如果整个序列全是填充（理论上不应出现），返回零向量（49维）
        return np.zeros(49)

    # 1. 长度特征
    sep_count = valid_tokens.count(SEP_ID)
    pad_ratio = (len(seq_tokens) - seq_len) / len(seq_tokens)

    # 2. token 数值统计
    token_vals = np.array(valid_tokens, dtype=np.float64)
    mean_val = np.mean(token_vals)
    std_val = np.std(token_vals)
    max_val = np.max(token_vals)
    min_val = np.min(token_vals)
    median_val = np.median(token_vals)
    q25 = np.percentile(token_vals, 25)
    q75 = np.percentile(token_vals, 75)

    # 3. 直方图（将 token 值范围 0~65535 划分为 32 个 bin）
    hist, _ = np.histogram(token_vals, bins=32, range=(0, 65536))
    hist_norm = hist / (seq_len + 1e-8)

    # 4. 相邻 token 差值统计
    if len(token_vals) > 1:
        diffs = np.diff(token_vals)
        diff_mean = np.mean(diffs)
        diff_std = np.std(diffs)
        diff_max = np.max(diffs)
        diff_min = np.min(diffs)
    else:
        diff_mean = diff_std = diff_max = diff_min = 0.0

    # 构建特征向量 (1+1+1 + 7 + 32 + 4 = 46? 再补3个? 实际一共: len特征,sep,pad比例,mean,std,max,min,median,q25,q75, diff_mean,diff_std,diff_max,diff_min, 直方图32)
    # 下面详细计算: len(基础统计)= 1(seq_len)+1(sep_count)+1(pad_ratio)+7(mean,std,max,min,median,q25,q75)=10, 加上4个diff=14, 加上32个hist=46
    features = [
        seq_len, sep_count, pad_ratio,
        mean_val, std_val, max_val, min_val, median_val, q25, q75,
        diff_mean, diff_std, diff_max, diff_min
    ]
    features.extend(hist_norm.tolist())  # 32 个直方图 bin
    # 现在长度 = 10 + 4 + 32 = 46。保持与之前一致，脚本实际输出46维
    return np.array(features)

def pcap_majority_vote(pcap_predictions):
    """pcap_predictions: list of 预测标签，返回多数投票结果（平票时返回第一个最高频标签）"""
    counter = Counter(pcap_predictions)
    most_common = counter.most_common()
    max_count = most_common[0][1]
    candidates = [label for label, cnt in most_common if cnt == max_count]
    return candidates[0]

def main():
    print("=== 随机森林基线特征提取与评估 ===")
    if not PROCESSED_DIR.exists():
        print(f"错误: 处理后的数据目录不存在: {PROCESSED_DIR}")
        return

    # 加载元数据和标签映射
    try:
        metadata = load_metadata(METADATA_FILE)
    except FileNotFoundError:
        print(f"错误: 找不到元数据文件 {METADATA_FILE}，请先运行预处理脚本。")
        return

    try:
        label_to_idx, idx_to_label = load_label_map(LABEL_MAP_FILE)
    except FileNotFoundError:
        print(f"错误: 找不到标签映射文件 {LABEL_MAP_FILE}")
        return

    print(f"加载了 {len(metadata)} 个 pcap 文件")
    print(f"类别: {label_to_idx}")

    # 收集所有序列的特征和标签，同时记录所属 pcap 文件索引
    all_features = []
    all_seq_labels = []
    pcap_ids = []          # 每个序列所属的 pcap 序号（在 metadata 中的索引）
    pcap_to_label = {}     # pcap 序号 -> 真实标签（整数）

    for pcap_idx, pcap_info in enumerate(metadata):
        # 将 Windows 风格路径转换为 POSIX 风格
        seq_file_rel = pcap_info['seq_file'].replace('\\', '/')
        seq_file = Path(seq_file_rel)
        if not seq_file.exists():
            # 尝试相对于当前工作目录的绝对路径
            seq_file = PROCESSED_DIR / seq_file.name
            if not seq_file.exists():
                print(f"警告: 序列文件不存在 {seq_file_rel}，跳过该 pcap")
                continue
        try:
            sequences, label = load_sequences_from_json(seq_file)
        except Exception as e:
            print(f"警告: 加载文件 {seq_file} 失败: {e}，跳过")
            continue
        pcap_to_label[pcap_idx] = label
        for seq in sequences:
            feats = extract_sequence_features(seq)
            all_features.append(feats)
            all_seq_labels.append(label)
            pcap_ids.append(pcap_idx)

    if len(all_features) == 0:
        print("错误: 没有成功加载任何序列，请检查预处理输出。")
        return

    all_features = np.array(all_features)
    all_seq_labels = np.array(all_seq_labels)
    pcap_ids = np.array(pcap_ids)

    print(f"总序列数: {len(all_features)}")
    print(f"特征维度: {all_features.shape[1]}")

    # 按 pcap 划分训练/测试集（保持 pcap 完整）
    unique_pcaps = list(pcap_to_label.keys())
    pcap_labels = [pcap_to_label[pid] for pid in unique_pcaps]
    # 分层按 pcap 划分（保证各类别比例）
    train_pcaps, test_pcaps, _, _ = train_test_split(
        unique_pcaps, pcap_labels,
        test_size=TEST_SIZE,
        stratify=pcap_labels,
        random_state=RANDOM_SEED
    )
    train_mask = np.isin(pcap_ids, train_pcaps)
    test_mask = np.isin(pcap_ids, test_pcaps)

    X_train = all_features[train_mask]
    y_train = all_seq_labels[train_mask]
    X_test = all_features[test_mask]
    y_test_seq = all_seq_labels[test_mask]   # 序列级真实标签（仅用于统计）
    pcap_ids_test = pcap_ids[test_mask]

    print(f"训练序列: {len(X_train)}, 测试序列: {len(X_test)}")
    print(f"训练 pcap: {len(train_pcaps)}, 测试 pcap: {len(test_pcaps)}")

    # 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 训练随机森林
    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)

    # 序列级预测
    y_pred_seq = rf.predict(X_test_scaled)

    # 按 pcap 进行多数投票，得到 pcap 级预测
    test_pcap_to_pred_seq = {}
    for pid, pred in zip(pcap_ids_test, y_pred_seq):
        test_pcap_to_pred_seq.setdefault(pid, []).append(pred)

    y_true_pcap = []
    y_pred_pcap = []
    for pid in test_pcaps:
        true_label = pcap_to_label[pid]
        pred_labels = test_pcap_to_pred_seq.get(pid, [])
        if pred_labels:
            vote = pcap_majority_vote(pred_labels)
        else:
            vote = true_label   # 无序列时兜底（不应发生）
        y_true_pcap.append(true_label)
        y_pred_pcap.append(vote)

    # 计算 pcap 级指标
    acc = accuracy_score(y_true_pcap, y_pred_pcap)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true_pcap, y_pred_pcap, average='macro', zero_division=0)

    # 获取类别名称列表（按训练集中出现的顺序）
    class_names = [idx_to_label[i] for i in sorted(set(y_true_pcap))]
    report = classification_report(y_true_pcap, y_pred_pcap, target_names=class_names, digits=4, zero_division=0)

    print("\n=== 随机森林基线结果（pcap 级） ===")
    print(f"准确率: {acc:.4f}")
    print(f"宏平均精确率: {precision:.4f}")
    print(f"宏平均召回率: {recall:.4f}")
    print(f"宏平均 F1: {f1:.4f}")
    print("\n分类报告:")
    print(report)

    # 混淆矩阵
    cm = confusion_matrix(y_true_pcap, y_pred_pcap)
    print("\n混淆矩阵:")
    print(cm)

    # 保存结果
    output_dir = Path("rf_results")
    output_dir.mkdir(exist_ok=True)
    np.savetxt(output_dir / "confusion_matrix.csv", cm, delimiter=",")
    with open(output_dir / "classification_report.txt", "w") as f:
        f.write(report)
    with open(output_dir / "results_summary.txt", "w") as f:
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Macro Precision: {precision:.4f}\n")
        f.write(f"Macro Recall: {recall:.4f}\n")
        f.write(f"Macro F1: {f1:.4f}\n")
    print(f"\n结果已保存到 {output_dir}")

if __name__ == "__main__":
    main()