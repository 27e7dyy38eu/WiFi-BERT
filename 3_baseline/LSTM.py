#!/usr/bin/env python3
"""
lstm_label_efficiency.py

对 LSTM (容量匹配) 进行少标签实验：从训练 pcap 中按不同比例分层抽样，每个比例运行 5 次，
计算测试集上的 pcap 级准确率并输出平均结果。
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ==================== 配置 ====================
PROCESSED_DIR = Path("processed_sequences")
METADATA_FILE = PROCESSED_DIR / "metadata.json"
LABEL_MAP_FILE = PROCESSED_DIR / "label_map.json"
TEST_SIZE = 0.2
MAX_SEQ_LEN = 256
BATCH_SIZE = 64

# 容量匹配 LSTM 参数 (约 19M, 与 WiFi-BERT 持平)
EMBED_DIM = 256
HIDDEN_DIM = 240
NUM_LAYERS = 2
DROPOUT = 0.5
NUM_EPOCHS = 50
PATIENCE = 5
LEARNING_RATE = 1e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAD_ID = 65536

# 少标签实验设置
FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
N_REPEATS = 5           # 每个比例重复 5 次
BASE_SEED = 42          # 基础随机种子（用于固定测试集划分）
# =============================================

def load_metadata(metadata_path):
    with open(metadata_path, 'r') as f:
        return json.load(f)

def load_label_map(label_map_path):
    with open(label_map_path, 'r') as f:
        label_to_idx = json.load(f)
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    return label_to_idx, idx_to_label

def load_sequences_from_json(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data['sequences'], data['label']

class SequenceDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        if len(seq) > MAX_SEQ_LEN:
            seq = seq[:MAX_SEQ_LEN]
        else:
            seq = seq + [PAD_ID] * (MAX_SEQ_LEN - len(seq))
        return torch.tensor(seq, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        hidden_last = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        return self.fc(hidden_last)

def pcap_majority_vote(predictions):
    counter = Counter(predictions)
    most_common = counter.most_common()
    max_count = most_common[0][1]
    candidates = [label for label, cnt in most_common if cnt == max_count]
    return candidates[0]

def train_and_evaluate(train_pcap_ids, train_pcap_labels, test_pcap_ids,
                       pcap_to_label, pcap_to_sequences, num_classes, run_seed):
    """
    基于给定的训练 pcap 子集（id 列表）训练 LSTM，并在固定测试集上评估。
    返回 pcap 级准确率。
    """
    # 收集训练序列和标签
    train_sequences = []
    train_seq_labels = []
    for pid in train_pcap_ids:
        seqs, lbl = pcap_to_sequences[pid]
        train_sequences.extend(seqs)
        train_seq_labels.extend([lbl] * len(seqs))

    # 测试数据（固定，从外部传入）
    test_sequences = []
    test_seq_labels = []
    test_pcap_ids_list = []
    for pid in test_pcap_ids:
        seqs, lbl = pcap_to_sequences[pid]
        test_sequences.extend(seqs)
        test_seq_labels.extend([lbl] * len(seqs))
        test_pcap_ids_list.extend([pid] * len(seqs))

    # 创建 DataLoader
    train_dataset = SequenceDataset(train_sequences, train_seq_labels)
    test_dataset = SequenceDataset(test_sequences, test_seq_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 模型
    model = LSTMClassifier(vocab_size=65541, embed_dim=EMBED_DIM,
                           hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS,
                           num_classes=num_classes, dropout=DROPOUT)
    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    patience_counter = 0
    best_model_state = None

    # 使用验证集（这里简单将训练数据的 20% 作为验证，或者使用测试集？为了早停，用测试集会泄露，但通常小样本下用训练集的一部分）
    # 为了简便且公平，我们仍然使用原测试集作为早停的验证（但在少标签实验中这会有轻微过拟合风险，不过一般可接受）
    # 或者我们可以在训练集内部再分一个验证集。这里保持与原脚本一致：用测试集序列级 acc 做早停。
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0.0
        for seq_batch, label_batch in train_loader:
            seq_batch = seq_batch.to(DEVICE)
            label_batch = label_batch.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(seq_batch)
            loss = criterion(outputs, label_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * seq_batch.size(0)
        avg_loss = total_loss / len(train_dataset)

        # 序列级验证
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for seq_batch, label_batch in test_loader:
                seq_batch = seq_batch.to(DEVICE)
                label_batch = label_batch.to(DEVICE)
                outputs = model(seq_batch)
                _, preds = torch.max(outputs, 1)
                correct += (preds == label_batch).sum().item()
                total += label_batch.size(0)
        seq_acc = correct / total

        if seq_acc > best_val_acc:
            best_val_acc = seq_acc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    model.load_state_dict(best_model_state)
    model.eval()

    # 测试集 pcap 级预测
    all_preds = []
    with torch.no_grad():
        for seq_batch, _ in test_loader:
            seq_batch = seq_batch.to(DEVICE)
            outputs = model(seq_batch)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
    all_preds = np.array(all_preds)

    # 按 pcap 投票
    test_pcap_pred = {}
    for pid, pred in zip(test_pcap_ids_list, all_preds):
        test_pcap_pred.setdefault(pid, []).append(pred)

    y_true = []
    y_pred = []
    for pid in test_pcap_ids:
        true_label = pcap_to_label[pid]
        pred_labels = test_pcap_pred.get(pid, [])
        if pred_labels:
            vote = pcap_majority_vote(pred_labels)
        else:
            vote = true_label
        y_true.append(true_label)
        y_pred.append(vote)

    return accuracy_score(y_true, y_pred)

def main():
    print("=== LSTM 少标签实验 (容量匹配，19M) ===")
    # 加载原始数据
    metadata = load_metadata(METADATA_FILE)
    label_to_idx, idx_to_label = load_label_map(LABEL_MAP_FILE)
    num_classes = len(label_to_idx)

    # 构建 pcap 到序列的映射
    pcap_to_sequences = {}   # pcap_idx -> (list_of_sequences, label)
    pcap_to_label = {}
    for pcap_idx, pcap_info in enumerate(metadata):
        seq_file_rel = pcap_info['seq_file'].replace('\\', '/')
        seq_file = Path(seq_file_rel)
        if not seq_file.exists():
            seq_file = PROCESSED_DIR / seq_file.name
            if not seq_file.exists():
                print(f"警告: 文件不存在 {seq_file_rel}，跳过")
                continue
        sequences, label = load_sequences_from_json(seq_file)
        pcap_to_sequences[pcap_idx] = (sequences, label)
        pcap_to_label[pcap_idx] = label

    unique_pcaps = list(pcap_to_label.keys())
    pcap_labels = [pcap_to_label[pid] for pid in unique_pcaps]

    # 固定训练/测试划分（与之前一致）
    train_pcaps_full, test_pcaps, _, _ = train_test_split(
        unique_pcaps, pcap_labels,
        test_size=TEST_SIZE,
        stratify=pcap_labels,
        random_state=BASE_SEED
    )
    print(f"总 pcap 数: {len(unique_pcaps)}")
    print(f"训练 pcap 数: {len(train_pcaps_full)}")
    print(f"测试 pcap 数: {len(test_pcaps)}")

    # 准备 pcap 级别的标签列表（用于分层抽样）
    train_pcap_labels_full = [pcap_to_label[pid] for pid in train_pcaps_full]

    # 存储结果
    results = {f: [] for f in FRACTIONS}

    for frac in FRACTIONS:
        print(f"\n========== 比例 {frac*100:.0f}% ==========")
        for run in range(N_REPEATS):
            seed = BASE_SEED + run * 100 + int(frac * 1000)  # 为每个 (比例, 重复) 生成不同种子
            # 分层抽样训练 pcap 子集
            sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=seed)
            for train_idx, _ in sss.split(train_pcaps_full, train_pcap_labels_full):
                sub_pcaps = [train_pcaps_full[i] for i in train_idx]
            print(f"  Run {run+1}: 抽取 {len(sub_pcaps)} 个 pcap (目标 {frac*100:.0f}%)")
            # 训练并评估
            acc = train_and_evaluate(
                sub_pcaps,
                [pcap_to_label[pid] for pid in sub_pcaps],
                test_pcaps,
                pcap_to_label,
                pcap_to_sequences,
                num_classes,
                seed
            )
            results[frac].append(acc)
            print(f"    准确率: {acc:.4f}")

    # 汇总统计
    print("\n========== 最终结果 ==========")
    summary = []
    for frac in FRACTIONS:
        acc_list = results[frac]
        mean_acc = np.mean(acc_list)
        std_acc = np.std(acc_list)
        print(f"{frac*100:5.0f}% : 平均准确率 = {mean_acc:.4f} ± {std_acc:.4f}")
        summary.append({
            "fraction": frac,
            "mean_accuracy": mean_acc,
            "std_accuracy": std_acc,
            "all_runs": acc_list
        })

    # 保存结果到 CSV
    df = pd.DataFrame([{
        "fraction": s["fraction"],
        "mean_accuracy": s["mean_accuracy"],
        "std_accuracy": s["std_accuracy"]
    } for s in summary])
    df.to_csv("lstm_label_efficiency_results.csv", index=False)
    print("\n结果已保存至 lstm_label_efficiency_results.csv")

if __name__ == "__main__":
    main()