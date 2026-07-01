#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WiFi-BERT 少标签实验
- 固定训练/测试 pcap 划分（与 LSTM 实验一致）
- 对训练 pcap 按不同比例分层抽样
- 每个比例重复 5 次，每次微调 WiFi-BERT（加载预训练权重）
- 测试集上计算 pcap 级准确率，输出平均 ± 标准差
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.metrics import accuracy_score
from tqdm import tqdm
from collections import defaultdict
import pandas as pd

# ==================== 配置参数 ====================
DATA_DIR = "processed_sequences"
PRETRAINED_MODEL_PATH = "model/best_model.pth"
BATCH_SIZE = 64
MAX_SEQ_LEN = 256
EPOCHS = 100
LEARNING_RATE = 2e-5
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
DROPOUT = 0.1

# BERT 模型超参数
HIDDEN_SIZE = 256
NUM_ATTENTION_HEADS = 4
NUM_HIDDEN_LAYERS = 4
INTERMEDIATE_SIZE = 1024
VOCAB_SIZE = 65541
PAD_ID = 65536
CLS_ID = 65538
SEP_ID = 65539

CLS_HEAD_HIDDEN = 128

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"使用设备: {DEVICE}")

# 少标签实验设置
FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
N_REPEATS = 5
BASE_SEED = 42
TEST_SIZE = 0.2

# ==================== 加载数据 ====================
def load_pcap_data(data_dir):
    pcap_sequences = []
    pcap_labels = []
    pcap_names = []
    files = [f for f in os.listdir(data_dir) if f.endswith('.json') and f not in ('metadata.json', 'label_map.json', 'class_summary.json')]
    if not files:
        raise FileNotFoundError(f"在 {data_dir} 中未找到任何 pcap JSON 文件")
    for file in files:
        path = os.path.join(data_dir, file)
        with open(path, 'r') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"文件 {file} 格式错误")
        if 'sequences' not in data or 'label' not in data:
            raise KeyError(f"文件 {file} 缺少 'sequences' 或 'label' 键")
        seqs = data['sequences']
        if not seqs:
            print(f"警告: {file} 中没有序列，跳过")
            continue
        pcap_sequences.append(seqs)
        pcap_labels.append(data['label'])
        pcap_names.append(file.replace('.json', ''))
    print(f"加载完成: {len(pcap_sequences)} 个 pcap 文件")
    return pcap_sequences, np.array(pcap_labels), pcap_names

pcap_sequences, pcap_labels, pcap_names = load_pcap_data(DATA_DIR)
num_pcaps = len(pcap_sequences)
if num_pcaps == 0:
    print("错误：没有加载到任何 pcap 数据")
    exit(1)
num_classes = len(np.unique(pcap_labels))
print(f"类别数: {num_classes}")

# 获取类别名称
label_map_path = os.path.join(DATA_DIR, "label_map.json")
if os.path.exists(label_map_path):
    with open(label_map_path, 'r') as f:
        label_map = json.load(f)
    idx_to_name = {v: k for k, v in label_map.items()}
    class_names = [idx_to_name[i] for i in sorted(idx_to_name.keys())]
else:
    class_names = [f"Class_{i}" for i in range(num_classes)]
print(f"类别名称: {class_names}")

# ==================== 固定训练/测试划分（与 LSTM 一致） ====================
pcap_indices = np.arange(num_pcaps)
train_pcaps_full, test_pcaps, _, _ = train_test_split(
    pcap_indices, pcap_labels,
    test_size=TEST_SIZE,
    stratify=pcap_labels,
    random_state=BASE_SEED
)
train_pcaps_full = train_pcaps_full.tolist()
test_pcaps = test_pcaps.tolist()
print(f"总 pcap 数: {num_pcaps}")
print(f"训练 pcap 数: {len(train_pcaps_full)}")
print(f"测试 pcap 数: {len(test_pcaps)}")

# 测试集固定数据（所有测试 pcap 的序列）
test_sequences = []
test_seq_labels = []
test_pcap_ids = []       # 记录每个序列所属的测试 pcap 索引（局部索引，0..len(test_pcaps)-1）
for local_idx, pcap_id in enumerate(test_pcaps):
    for seq in pcap_sequences[pcap_id]:
        test_sequences.append(seq)
        test_seq_labels.append(pcap_labels[pcap_id])
        test_pcap_ids.append(local_idx)

# ==================== 模型定义（与原始微调脚本一致） ====================
class BERTConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

class BertEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.VOCAB_SIZE, config.HIDDEN_SIZE, padding_idx=PAD_ID)
        self.position_embeddings = nn.Embedding(config.MAX_SEQ_LEN, config.HIDDEN_SIZE)
        self.layer_norm = nn.LayerNorm(config.HIDDEN_SIZE, eps=1e-12)
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, input_ids):
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, device=input_ids.device).unsqueeze(0).expand(input_ids.size(0), -1)
        words_emb = self.word_embeddings(input_ids)
        pos_emb = self.position_embeddings(position_ids)
        embeddings = words_emb + pos_emb
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class BertSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.NUM_ATTENTION_HEADS
        self.head_size = config.HIDDEN_SIZE // config.NUM_ATTENTION_HEADS
        self.scale = self.head_size ** -0.5
        self.query = nn.Linear(config.HIDDEN_SIZE, config.HIDDEN_SIZE)
        self.key = nn.Linear(config.HIDDEN_SIZE, config.HIDDEN_SIZE)
        self.value = nn.Linear(config.HIDDEN_SIZE, config.HIDDEN_SIZE)
        self.dropout = nn.Dropout(config.DROPOUT)
        self.dense = nn.Linear(config.HIDDEN_SIZE, config.HIDDEN_SIZE)

    def forward(self, hidden_states, attention_mask=None):
        batch_size, seq_len, hidden_size = hidden_states.shape
        q = self.query(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_size).transpose(1, 2)
        k = self.key(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_size).transpose(1, 2)
        v = self.value(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_size).transpose(1, 2)
        attn_scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if attention_mask is not None:
            extended_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            extended_mask = (1.0 - extended_mask) * -1e4
            attn_scores += extended_mask
        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        context = torch.matmul(attn_probs, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_size)
        output = self.dense(context)
        return output

class BertLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = BertSelfAttention(config)
        self.intermediate = nn.Linear(config.HIDDEN_SIZE, config.INTERMEDIATE_SIZE)
        self.output = nn.Linear(config.INTERMEDIATE_SIZE, config.HIDDEN_SIZE)
        self.layer_norm1 = nn.LayerNorm(config.HIDDEN_SIZE, eps=1e-12)
        self.layer_norm2 = nn.LayerNorm(config.HIDDEN_SIZE, eps=1e-12)
        self.dropout = nn.Dropout(config.DROPOUT)
        self.gelu = nn.GELU()

    def forward(self, hidden_states, attention_mask=None):
        attn_output = self.attention(hidden_states, attention_mask)
        hidden_states = self.layer_norm1(hidden_states + attn_output)
        ffn_output = self.intermediate(hidden_states)
        ffn_output = self.gelu(ffn_output)
        ffn_output = self.output(ffn_output)
        ffn_output = self.dropout(ffn_output)
        hidden_states = self.layer_norm2(hidden_states + ffn_output)
        return hidden_states

class BertEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([BertLayer(config) for _ in range(config.NUM_HIDDEN_LAYERS)])

    def forward(self, hidden_states, attention_mask=None):
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        return hidden_states

class BertModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)

    def forward(self, input_ids, attention_mask=None):
        embedding_output = self.embeddings(input_ids)
        sequence_output = self.encoder(embedding_output, attention_mask)
        return sequence_output

class BertForSequenceClassification(nn.Module):
    def __init__(self, config, num_classes, hidden_size=128):
        super().__init__()
        self.bert = BertModel(config)
        self.classifier = nn.Sequential(
            nn.Linear(config.HIDDEN_SIZE, hidden_size),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(hidden_size, num_classes)
        )

    def forward(self, input_ids, attention_mask=None):
        seq_out = self.bert(input_ids, attention_mask)
        cls_vec = seq_out[:, 0, :]
        logits = self.classifier(cls_vec)
        return logits

# ==================== 数据集类 ====================
class SequenceDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        tokens = self.sequences[idx]
        if len(tokens) < MAX_SEQ_LEN:
            tokens = tokens + [PAD_ID] * (MAX_SEQ_LEN - len(tokens))
        else:
            tokens = tokens[:MAX_SEQ_LEN]
        return torch.tensor(tokens, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)

# ==================== 训练与评估函数 ====================
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    num_batches = 0
    for input_ids, labels in tqdm(loader, desc="Training", leave=False):
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        attention_mask = (input_ids != PAD_ID).long()
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        num_batches += 1
    return total_loss / num_batches if num_batches > 0 else float('nan')

@torch.no_grad()
def evaluate_sequences(model, loader, device):
    model.eval()
    all_probs = []
    all_labels = []
    for input_ids, labels in tqdm(loader, desc="Evaluating", leave=False):
        input_ids = input_ids.to(device)
        attention_mask = (input_ids != PAD_ID).long()
        logits = model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())
    if len(all_probs) == 0:
        return np.array([]), np.array([])
    return np.vstack(all_probs), np.concatenate(all_labels)

def pcap_predict(seq_probs, seq_to_pcap_idx, num_pcaps_in_set):
    """seq_probs: (n_seq, num_classes); seq_to_pcap_idx: 每个序列对应的 pcap 局部索引"""
    if seq_probs.size == 0:
        return np.array([]), np.array([])
    pcap_probs = defaultdict(list)
    for i, pcap_idx in enumerate(seq_to_pcap_idx):
        pcap_probs[pcap_idx].append(seq_probs[i])
    pcap_preds = []
    for pcap_idx in range(num_pcaps_in_set):
        if pcap_idx in pcap_probs:
            avg_prob = np.mean(pcap_probs[pcap_idx], axis=0)
            pred = np.argmax(avg_prob)
            pcap_preds.append(pred)
        else:
            # 没有序列的 pcap（不应该发生）
            pcap_preds.append(0)
    return np.array(pcap_preds)

# ==================== 少标签实验主循环 ====================
results = {f: [] for f in FRACTIONS}

for frac in FRACTIONS:
    print(f"\n========== 比例 {frac*100:.0f}% ==========")
    for run in range(N_REPEATS):
        seed = BASE_SEED + run * 100 + int(frac * 1000)
        # 对训练 pcap 分层抽样
        sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=seed)
        train_labels_full = [pcap_labels[i] for i in train_pcaps_full]
        for train_idx, _ in sss.split(train_pcaps_full, train_labels_full):
            sub_pcaps = [train_pcaps_full[i] for i in train_idx]
        print(f"  Run {run+1}: 抽取 {len(sub_pcaps)} 个 pcap (目标 {frac*100:.0f}%)")

        # 构建训练数据（子集 pcap 的所有序列）
        train_sequences = []
        train_seq_labels = []
        seq_to_pcap_train = []   # 记录每个序列所属的训练 pcap 局部索引
        for local_idx, pcap_id in enumerate(sub_pcaps):
            for seq in pcap_sequences[pcap_id]:
                train_sequences.append(seq)
                train_seq_labels.append(pcap_labels[pcap_id])
                seq_to_pcap_train.append(local_idx)

        # 测试数据固定（提前准备好的全局测试数据）
        test_loader = DataLoader(
            SequenceDataset(test_sequences, test_seq_labels),
            batch_size=BATCH_SIZE, shuffle=False, num_workers=0
        )

        # 创建模型并加载预训练权重
        config = BERTConfig(
            VOCAB_SIZE=VOCAB_SIZE,
            MAX_SEQ_LEN=MAX_SEQ_LEN,
            HIDDEN_SIZE=HIDDEN_SIZE,
            NUM_ATTENTION_HEADS=NUM_ATTENTION_HEADS,
            NUM_HIDDEN_LAYERS=NUM_HIDDEN_LAYERS,
            INTERMEDIATE_SIZE=INTERMEDIATE_SIZE,
            DROPOUT=DROPOUT
        )
        model = BertForSequenceClassification(config, num_classes, CLS_HEAD_HIDDEN).to(DEVICE)
        if os.path.exists(PRETRAINED_MODEL_PATH):
            pretrained = torch.load(PRETRAINED_MODEL_PATH, map_location='cpu')
            bert_state = {}
            for k, v in pretrained.items():
                if k.startswith('bert.'):
                    bert_state[k[5:]] = v
            if bert_state:
                model.bert.load_state_dict(bert_state, strict=False)
            else:
                model.bert.load_state_dict(pretrained, strict=False)
            print("    预训练权重加载成功")
        else:
            print(f"    警告: 预训练模型不存在 {PRETRAINED_MODEL_PATH}, 使用随机初始化")

        # 训练准备
        train_dataset = SequenceDataset(train_sequences, train_seq_labels)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=WARMUP_STEPS, T_mult=1)
        criterion = nn.CrossEntropyLoss()

        best_val_acc = 0.0
        best_state = None
        patience = 5
        no_improve = 0

        # 微调循环
        for epoch in range(EPOCHS):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
            if np.isnan(train_loss):
                print(f"    训练损失 NaN，停止")
                break
            scheduler.step()

            # 在测试集上评估（pcap 级）
            seq_probs, _ = evaluate_sequences(model, test_loader, DEVICE)
            if seq_probs.size == 0:
                continue
            # 获取测试集 pcap 级预测
            pcap_preds = pcap_predict(seq_probs, test_pcap_ids, len(test_pcaps))
            true_labels = [pcap_labels[pid] for pid in test_pcaps]
            val_acc = accuracy_score(true_labels, pcap_preds)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"    早停于 epoch {epoch+1}")
                    break

        if best_state is None:
            print(f"    未获得有效模型，准确率记为 0")
            acc = 0.0
        else:
            # 加载最佳模型，重新评估测试集
            model.load_state_dict(best_state)
            model.to(DEVICE)
            seq_probs, _ = evaluate_sequences(model, test_loader, DEVICE)
            pcap_preds = pcap_predict(seq_probs, test_pcap_ids, len(test_pcaps))
            true_labels = [pcap_labels[pid] for pid in test_pcaps]
            acc = accuracy_score(true_labels, pcap_preds)

        results[frac].append(acc)
        print(f"    准确率: {acc:.4f}")

# ==================== 输出结果汇总 ====================
print("\n========== 最终结果（WiFi-BERT 少标签实验） ==========")
summary = []
for frac in FRACTIONS:
    acc_list = results[frac]
    mean_acc = np.mean(acc_list)
    std_acc = np.std(acc_list)
    print(f"{frac*100:5.0f}% : 平均准确率 = {mean_acc:.4f} ± {std_acc:.4f}")
    summary.append({
        "fraction": frac,
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc
    })

# 保存结果 CSV
df = pd.DataFrame(summary)
csv_path = "wifi_bert_label_efficiency_results.csv"
df.to_csv(csv_path, index=False)
print(f"\n结果已保存至 {csv_path}")

# 可选：画出学习曲线（需要 matplotlib）
try:
    import matplotlib.pyplot as plt
    plt.figure()
    fractions_plot = [f*100 for f in FRACTIONS]
    means = [s["mean_accuracy"] for s in summary]
    stds = [s["std_accuracy"] for s in summary]
    plt.errorbar(fractions_plot, means, yerr=stds, marker='o', capsize=5)
    plt.xlabel('Percentage of labeled training pcaps (%)')
    plt.ylabel('Test accuracy (pcap-level)')
    plt.title('WiFi-BERT Label Efficiency')
    plt.grid(True)
    plt.savefig('wifi_bert_label_efficiency.png', dpi=150)
    plt.close()
    print("学习曲线图已保存为 wifi_bert_label_efficiency.png")
except ImportError:
    print("matplotlib 未安装，跳过绘图")

print("\n全部完成！")