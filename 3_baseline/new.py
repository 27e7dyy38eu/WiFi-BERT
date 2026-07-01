#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wi-Fi 流量分类微调脚本（重新训练版）- 以序列级准确率为准
- 按 pcap 分层 80/20 划分
- 使用差分学习率（BERT层低学习率，分类头正常学习率）
- 早停基于测试集序列级准确率
- 最终输出序列级指标为主
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from collections import defaultdict
import csv

# ==================== 配置参数 ====================
DATA_DIR = "newdata"                        # 新数据集目录
PRETRAINED_MODEL_PATH = "model/best_model.pth"  # 原始2字节预训练模型
MODEL_SAVE_DIR = "newmodel"                # 微调模型保存目录
CONFUSION_MATRIX_DIR = "confusion_matrices_single"

BATCH_SIZE = 64
MAX_SEQ_LEN = 256
EPOCHS = 100
LEARNING_RATE = 2e-5        # 分类头学习率
BERT_LR = 2e-6              # BERT层学习率
USE_DIFF_LR = True          # 是否使用差分学习率
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
DROPOUT = 0.1
RANDOM_SEED = 42
TEST_SIZE = 0.2
PATIENCE = 5                # 早停耐心（基于测试集序列级准确率）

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

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(CONFUSION_MATRIX_DIR, exist_ok=True)

# ==================== 1. 加载数据 ====================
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
    
    print(f"加载完成: {len(pcap_sequences)} 个 pcap 文件，总序列数 {sum(len(s) for s in pcap_sequences)}")
    return pcap_sequences, np.array(pcap_labels), pcap_names

pcap_sequences, pcap_labels, pcap_names = load_pcap_data(DATA_DIR)
num_pcaps = len(pcap_sequences)
if num_pcaps == 0:
    print("错误：没有加载到任何 pcap 数据，请检查 DATA_DIR 路径。")
    exit(1)
num_classes = len(np.unique(pcap_labels))
print(f"类别数: {num_classes}")

label_map_path = os.path.join(DATA_DIR, "label_map.json")
if os.path.exists(label_map_path):
    with open(label_map_path, 'r') as f:
        label_map = json.load(f)
    idx_to_name = {v: k for k, v in label_map.items()}
    class_names = [idx_to_name[i] for i in sorted(idx_to_name.keys())]
else:
    class_names = [f"Class_{i}" for i in range(num_classes)]
print(f"类别名称: {class_names}")

# ==================== 2. BERT 模型定义 ====================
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

# ==================== 3. 数据集类 ====================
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

# ==================== 4. 训练与评估函数 ====================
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
    """返回序列概率和真实标签"""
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

def pcap_predict_vote(seq_probs, seq_to_pcap_idx, pcap_ids, all_pcap_labels):
    """投票法pcap级预测（仅用于参考，不用于早停）"""
    if seq_probs.size == 0:
        return np.array([]), np.array([])
    pcap_preds = []
    pcap_true = []
    pcap_votes = defaultdict(list)
    for i, pcap_local_idx in enumerate(seq_to_pcap_idx):
        pred_class = np.argmax(seq_probs[i])
        pcap_votes[pcap_local_idx].append(pred_class)
    for pcap_local_idx, votes in pcap_votes.items():
        pred = np.bincount(votes).argmax()
        pcap_preds.append(pred)
        pcap_global_idx = pcap_ids[pcap_local_idx]
        pcap_true.append(all_pcap_labels[pcap_global_idx])
    return np.array(pcap_preds), np.array(pcap_true)

def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"混淆矩阵图片已保存: {save_path}")

# ==================== 5. 按 pcap 分层划分训练/测试集 ====================
print("\n=== 按 pcap 分层划分训练/测试集 ===")
pcap_indices = np.arange(num_pcaps)
train_pcap_idx, test_pcap_idx, _, _ = train_test_split(
    pcap_indices, pcap_labels,
    test_size=TEST_SIZE,
    stratify=pcap_labels,
    random_state=RANDOM_SEED
)
print(f"训练 pcap 数量: {len(train_pcap_idx)} ({(len(train_pcap_idx)/num_pcaps)*100:.1f}%)")
print(f"测试 pcap 数量: {len(test_pcap_idx)} ({(len(test_pcap_idx)/num_pcaps)*100:.1f}%)")

train_sequences, train_seq_labels, seq_to_pcap_train = [], [], []
for local_idx, pcap_id in enumerate(train_pcap_idx):
    for seq in pcap_sequences[pcap_id]:
        train_sequences.append(seq)
        train_seq_labels.append(pcap_labels[pcap_id])
        seq_to_pcap_train.append(local_idx)

test_sequences, test_seq_labels, seq_to_pcap_test = [], [], []
for local_idx, pcap_id in enumerate(test_pcap_idx):
    for seq in pcap_sequences[pcap_id]:
        test_sequences.append(seq)
        test_seq_labels.append(pcap_labels[pcap_id])
        seq_to_pcap_test.append(local_idx)

print(f"训练序列数: {len(train_sequences)}")
print(f"测试序列数: {len(test_sequences)}")

train_dataset = SequenceDataset(train_sequences, train_seq_labels)
test_dataset = SequenceDataset(test_sequences, test_seq_labels)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ==================== 6. 初始化模型并加载预训练权重 ====================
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

if not os.path.exists(PRETRAINED_MODEL_PATH):
    raise FileNotFoundError(f"预训练模型不存在: {PRETRAINED_MODEL_PATH}")
pretrained = torch.load(PRETRAINED_MODEL_PATH, map_location='cpu')
bert_state = {}
for k, v in pretrained.items():
    if k.startswith('bert.'):
        bert_state[k[5:]] = v
if bert_state:
    model.bert.load_state_dict(bert_state, strict=False)
    print("预训练权重加载成功（从 BertForMLM 提取 BERT 部分）")
else:
    model.bert.load_state_dict(pretrained, strict=False)
    print("预训练权重加载成功（直接加载）")

# 优化器（差分学习率）
if USE_DIFF_LR:
    optimizer = AdamW([
        {'params': model.bert.parameters(), 'lr': BERT_LR},
        {'params': model.classifier.parameters(), 'lr': LEARNING_RATE}
    ], weight_decay=WEIGHT_DECAY)
    print(f"使用差分学习率: BERT层学习率={BERT_LR}, 分类头学习率={LEARNING_RATE}")
else:
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    print(f"使用统一学习率: {LEARNING_RATE}")

scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=WARMUP_STEPS, T_mult=1)
criterion = nn.CrossEntropyLoss()

# ==================== 7. 微调训练（早停基于序列级准确率） ====================
best_seq_acc = 0
best_state = None
no_improve = 0

print("\n=== 开始微调 ===")
for epoch in range(EPOCHS):
    train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
    if np.isnan(train_loss):
        print("训练损失为 NaN，停止")
        break
    scheduler.step()
    
    # 测试集评估（序列级）
    test_probs, test_true = evaluate_sequences(model, test_loader, DEVICE)
    if test_probs.size == 0:
        print("测试集为空，跳过评估")
        continue
    test_preds = np.argmax(test_probs, axis=1)
    test_seq_acc = accuracy_score(test_true, test_preds)
    
    # 可选：同时计算pcap级准确率供参考（不影响早停）
    pcap_preds, pcap_true = pcap_predict_vote(test_probs, seq_to_pcap_test, test_pcap_idx, pcap_labels)
    test_pcap_acc = accuracy_score(pcap_true, pcap_preds) if len(pcap_true) > 0 else 0.0
    
    print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, test_seq_acc={test_seq_acc:.4f}, test_pcap_acc={test_pcap_acc:.4f}")
    
    # 早停基于序列级准确率
    if test_seq_acc > best_seq_acc:
        best_seq_acc = test_seq_acc
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        no_improve = 0
        print(f"  -> 新的最佳序列准确率: {best_seq_acc:.4f}")
    else:
        no_improve += 1
        if no_improve >= PATIENCE:
            print(f"早停于 epoch {epoch+1} (连续{PATIENCE}轮序列准确率未提升)")
            break

if best_state is None:
    print("未获得有效模型，退出")
    exit(1)

model.load_state_dict(best_state)
model.to(DEVICE)

# ==================== 8. 最终评估（以序列级为主） ====================
print("\n=== 最终测试集评估 ===")
test_probs, test_true = evaluate_sequences(model, test_loader, DEVICE)
test_preds = np.argmax(test_probs, axis=1)
seq_acc = accuracy_score(test_true, test_preds)
seq_f1 = f1_score(test_true, test_preds, average='macro')
seq_prec = precision_score(test_true, test_preds, average='macro', zero_division=0)
seq_rec = recall_score(test_true, test_preds, average='macro', zero_division=0)

print(f"\n【序列级指标（主要）】")
print(f"准确率: {seq_acc:.4f}")
print(f"宏平均精确率: {seq_prec:.4f}")
print(f"宏平均召回率: {seq_rec:.4f}")
print(f"宏平均 F1: {seq_f1:.4f}")

# 可选：pcap级指标作为参考
pcap_preds, pcap_true = pcap_predict_vote(test_probs, seq_to_pcap_test, test_pcap_idx, pcap_labels)
if len(pcap_true) > 0:
    pcap_acc = accuracy_score(pcap_true, pcap_preds)
    print(f"\n【pcap级指标（参考）】")
    print(f"准确率: {pcap_acc:.4f}")

# 混淆矩阵（序列级）
cm = confusion_matrix(test_true, test_preds)
print("\n【序列级混淆矩阵】")
print(cm)
cm_save_path = os.path.join(CONFUSION_MATRIX_DIR, "confusion_matrix_sequence_test.png")
plot_confusion_matrix(cm, class_names, cm_save_path, title="WiFi-BERT Test Set (Sequence-level)")

# 归一化混淆矩阵
cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
cm_norm = np.nan_to_num(cm_norm)
plt.figure(figsize=(10, 8))
sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title("WiFi-BERT Test Set Normalized Confusion Matrix (Sequence-level)")
plt.tight_layout()
cm_norm_save_path = os.path.join(CONFUSION_MATRIX_DIR, "confusion_matrix_sequence_norm.png")
plt.savefig(cm_norm_save_path, dpi=300)
plt.close()
print(f"归一化混淆矩阵已保存: {cm_norm_save_path}")

# 序列级分类报告
report = classification_report(test_true, test_preds, target_names=class_names, digits=4, zero_division=0)
print("\n【序列级分类报告】")
print(report)

# 保存序列级指标 CSV
csv_path = "per_class_metrics_sequence_test.csv"
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['Class', 'Precision', 'Recall', 'F1-score', 'Support'])
    report_dict = classification_report(test_true, test_preds, target_names=class_names, output_dict=True, zero_division=0)
    for cls in class_names:
        writer.writerow([cls, 
                         round(report_dict[cls]['precision'], 4),
                         round(report_dict[cls]['recall'], 4),
                         round(report_dict[cls]['f1-score'], 4),
                         report_dict[cls]['support']])
    writer.writerow(['Macro avg', 
                     round(report_dict['macro avg']['precision'], 4),
                     round(report_dict['macro avg']['recall'], 4),
                     round(report_dict['macro avg']['f1-score'], 4),
                     ''])
    writer.writerow(['Weighted avg', 
                     round(report_dict['weighted avg']['precision'], 4),
                     round(report_dict['weighted avg']['recall'], 4),
                     round(report_dict['weighted avg']['f1-score'], 4),
                     ''])
print(f"序列级每类指标已保存至 {csv_path}")

# 保存最佳模型
best_model_path = os.path.join(MODEL_SAVE_DIR, "best_model_sequence.pth")
torch.save(best_state, best_model_path)
print(f"最佳模型已保存至 {best_model_path}")

# 保存模型配置
config_info = {
    "vocab_size": VOCAB_SIZE,
    "max_seq_len": MAX_SEQ_LEN,
    "hidden_size": HIDDEN_SIZE,
    "num_attention_heads": NUM_ATTENTION_HEADS,
    "num_hidden_layers": NUM_HIDDEN_LAYERS,
    "intermediate_size": INTERMEDIATE_SIZE,
    "dropout": DROPOUT,
    "pad_id": PAD_ID,
    "cls_id": CLS_ID,
    "sep_id": SEP_ID,
    "num_classes": num_classes,
    "cls_head_hidden": CLS_HEAD_HIDDEN
}
with open(os.path.join(MODEL_SAVE_DIR, "model_config.json"), "w") as f:
    json.dump(config_info, f, indent=2)
print("模型配置已保存至", os.path.join(MODEL_SAVE_DIR, "model_config.json"))

print("\n全部完成！")