#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
继续微调脚本（带pcap级测试集划分）- 每轮输出测试正确率 + 早停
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
import random

# ==================== 配置参数 ====================
NEW_DATA_DIR = "newdata"
PRETRAINED_MODEL_PATH = "finetuned_models_single/best_model.pth"
MODEL_SAVE_DIR = "finetuned_models_hotspot"
CONFUSION_MATRIX_DIR = "confusion_matrices_hotspot"

BATCH_SIZE = 64
MAX_SEQ_LEN = 256
EPOCHS = 20
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01
DROPOUT = 0.1
WARMUP_STEPS = 100
PATIENCE = 5                     # 早停基于测试pcap准确率

USE_AUGMENTATION = True
AUGMENT_TIMES = 3
MASK_PROB = 0.15
REPLACE_PROB = 0.8

TEST_PCAP_PER_CLASS = 1
RANDOM_SEED = 42
FIXED_TEST_PCAPS = None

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

# ==================== 辅助函数 ====================
def augment_sequence(tokens, mask_prob, replace_prob, pad_id):
    tokens = tokens.copy()
    for i in range(len(tokens)):
        if random.random() < mask_prob:
            if random.random() < replace_prob:
                tokens[i] = pad_id
    return tokens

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

def pcap_predict_vote(seq_probs, seq_to_pcap_idx, pcap_labels):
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
        pcap_true.append(pcap_labels[pcap_local_idx])
    return np.array(pcap_preds), np.array(pcap_true)

def plot_confusion_matrix(cm, class_names, save_path, title):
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

print("\n=== 加载新采集的热点数据 ===")
hotspot_sequences, hotspot_labels, hotspot_names = load_pcap_data(NEW_DATA_DIR)
num_pcaps = len(hotspot_sequences)
if num_pcaps == 0:
    print("错误：没有加载到任何新数据")
    exit(1)

unique_labels = np.unique(hotspot_labels)
num_classes = len(unique_labels)
print(f"新数据中包含的类别数: {num_classes}, 标签: {unique_labels}")

# 获取类别名称
label_map_path = os.path.join(NEW_DATA_DIR, "label_map.json")
if os.path.exists(label_map_path):
    with open(label_map_path, 'r') as f:
        label_map = json.load(f)
    idx_to_name = {v: k for k, v in label_map.items()}
    class_names = [idx_to_name[i] for i in sorted(idx_to_name.keys())]
else:
    class_names = [f"Class_{i}" for i in range(num_classes)]
print(f"类别名称: {class_names}")

# ==================== 2. 划分训练/测试pcap ====================
print("\n=== 划分训练/测试pcap ===")
pcap_indices = np.arange(num_pcaps)
train_pcap_idx, test_pcap_idx = [], []
for label in unique_labels:
    label_mask = (hotspot_labels == label)
    label_indices = pcap_indices[label_mask]
    n_pcaps_label = len(label_indices)
    if n_pcaps_label < TEST_PCAP_PER_CLASS + 1:
        print(f"警告: 类别 {label} ({class_names[label]}) 只有 {n_pcaps_label} 个pcap，无法留出测试集，将全部用于训练")
        train_pcap_idx.extend(label_indices)
        continue
    if FIXED_TEST_PCAPS is not None and label in FIXED_TEST_PCAPS:
        test_name = FIXED_TEST_PCAPS[label]
        test_idx = None
        for i, name in enumerate(hotspot_names):
            if name == test_name.replace('.json', ''):
                test_idx = i
                break
        if test_idx is None:
            raise ValueError(f"指定的测试pcap {test_name} 不存在")
        if hotspot_labels[test_idx] != label:
            raise ValueError(f"测试pcap {test_name} 的标签 {hotspot_labels[test_idx]} 与类别 {label} 不符")
        train_idx = [i for i in label_indices if i != test_idx]
        test_idx = [test_idx]
    else:
        train_idx, test_idx = train_test_split(
            label_indices,
            test_size=TEST_PCAP_PER_CLASS,
            random_state=RANDOM_SEED,
            stratify=None
        )
    train_pcap_idx.extend(train_idx)
    test_pcap_idx.extend(test_idx)

train_pcap_idx = sorted(train_pcap_idx)
test_pcap_idx = sorted(test_pcap_idx)
print(f"训练pcap数量: {len(train_pcap_idx)}")
print(f"测试pcap数量: {len(test_pcap_idx)}")
for label in unique_labels:
    n_train = sum(1 for i in train_pcap_idx if hotspot_labels[i] == label)
    n_test = sum(1 for i in test_pcap_idx if hotspot_labels[i] == label)
    print(f"  类别 {class_names[label]}: 训练 {n_train} 个pcap, 测试 {n_test} 个pcap")

# ==================== 3. 构建训练集和测试集 ====================
def extract_sequences_from_pcaps(pcap_sequences, pcap_labels, pcap_indices):
    all_seqs = []
    all_labels = []
    seq_to_pcap = []
    for local_idx, pcap_id in enumerate(pcap_indices):
        for seq in pcap_sequences[pcap_id]:
            all_seqs.append(seq)
            all_labels.append(pcap_labels[pcap_id])
            seq_to_pcap.append(local_idx)
    return all_seqs, all_labels, seq_to_pcap

train_sequences, train_seq_labels, train_seq_to_pcap = extract_sequences_from_pcaps(
    hotspot_sequences, hotspot_labels, train_pcap_idx)
test_sequences, test_seq_labels, test_seq_to_pcap = extract_sequences_from_pcaps(
    hotspot_sequences, hotspot_labels, test_pcap_idx)

print(f"训练集序列数: {len(train_sequences)}")
print(f"测试集序列数: {len(test_sequences)}")

# 数据增强（仅训练集）
if USE_AUGMENTATION:
    print(f"应用数据增强，每个原始序列生成 {AUGMENT_TIMES} 个增强版本")
    aug_seqs = []
    aug_labels = []
    for _ in range(AUGMENT_TIMES):
        for seq, lbl in zip(train_sequences, train_seq_labels):
            aug_seqs.append(augment_sequence(seq, MASK_PROB, REPLACE_PROB, PAD_ID))
            aug_labels.append(lbl)
    train_sequences.extend(aug_seqs)
    train_seq_labels.extend(aug_labels)
    train_seq_to_pcap.extend(train_seq_to_pcap * AUGMENT_TIMES)
    print(f"增强后训练集序列数: {len(train_sequences)}")

# 数据集类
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

train_dataset = SequenceDataset(train_sequences, train_seq_labels)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_dataset = SequenceDataset(test_sequences, test_seq_labels)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ==================== 4. 模型定义 ====================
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

config = BERTConfig(
    VOCAB_SIZE=VOCAB_SIZE,
    MAX_SEQ_LEN=MAX_SEQ_LEN,
    HIDDEN_SIZE=HIDDEN_SIZE,
    NUM_ATTENTION_HEADS=NUM_ATTENTION_HEADS,
    NUM_HIDDEN_LAYERS=NUM_HIDDEN_LAYERS,
    INTERMEDIATE_SIZE=INTERMEDIATE_SIZE,
    DROPOUT=DROPOUT
)

# ==================== 5. 加载已有微调模型 ====================
print(f"\n=== 加载已有微调模型: {PRETRAINED_MODEL_PATH} ===")
model = BertForSequenceClassification(config, num_classes, CLS_HEAD_HIDDEN).to(DEVICE)

if not os.path.exists(PRETRAINED_MODEL_PATH):
    raise FileNotFoundError(f"模型文件不存在: {PRETRAINED_MODEL_PATH}")

checkpoint = torch.load(PRETRAINED_MODEL_PATH, map_location='cpu')
if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
    model.load_state_dict(checkpoint['model_state_dict'])
else:
    model.load_state_dict(checkpoint)
print("模型加载成功")

# ==================== 6. 优化器 ====================
optimizer_grouped = [
    {'params': model.bert.parameters(), 'lr': LEARNING_RATE * 0.1},
    {'params': model.classifier.parameters(), 'lr': LEARNING_RATE}
]
optimizer = AdamW(optimizer_grouped, weight_decay=WEIGHT_DECAY)
scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=WARMUP_STEPS, T_mult=1)
criterion = nn.CrossEntropyLoss()

# ==================== 7. 微调前评估 ====================
print("\n=== 微调前在测试pcap上的性能 ===")
test_seq_probs_before, test_seq_true_before = evaluate_sequences(model, test_loader, DEVICE)
if test_seq_probs_before.size > 0:
    test_seq_preds_before = np.argmax(test_seq_probs_before, axis=1)
    seq_acc_before = accuracy_score(test_seq_true_before, test_seq_preds_before)
    print(f"序列级准确率: {seq_acc_before:.4f}")
    
    test_pcap_labels = [hotspot_labels[idx] for idx in test_pcap_idx]
    pcap_preds_before, pcap_true_before = pcap_predict_vote(
        test_seq_probs_before, test_seq_to_pcap, test_pcap_labels)
    if len(pcap_true_before) > 0:
        pcap_acc_before = accuracy_score(pcap_true_before, pcap_preds_before)
        print(f"pcap级准确率: {pcap_acc_before:.4f}")
else:
    print("测试集为空，跳过评估")
    # 若测试集为空，则无法进行早停，直接设置一个标志
    test_pcap_labels = []
    test_seq_to_pcap = []

# ==================== 8. 继续微调（每轮输出测试正确率） ====================
print("\n=== 开始继续微调（每轮后测试） ===")
best_test_acc = -1.0
best_state = None
no_improve = 0

for epoch in range(EPOCHS):
    train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
    if np.isnan(train_loss):
        print("训练损失为 NaN，停止")
        break
    scheduler.step()
    
    # 每个epoch后在测试集上评估（如果有测试集）
    if len(test_sequences) > 0:
        test_seq_probs, test_seq_true = evaluate_sequences(model, test_loader, DEVICE)
        if test_seq_probs.size > 0:
            test_seq_preds = np.argmax(test_seq_probs, axis=1)
            seq_acc = accuracy_score(test_seq_true, test_seq_preds)
            
            # pcap级准确率
            pcap_preds, pcap_true = pcap_predict_vote(test_seq_probs, test_seq_to_pcap, test_pcap_labels)
            pcap_acc = accuracy_score(pcap_true, pcap_preds) if len(pcap_true) > 0 else 0.0
            
            print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, test_seq_acc={seq_acc:.4f}, test_pcap_acc={pcap_acc:.4f}")
            
            # 早停基于测试pcap准确率
            if pcap_acc > best_test_acc:
                best_test_acc = pcap_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
                print(f"  -> 新的最佳pcap准确率: {best_test_acc:.4f}")
            else:
                no_improve += 1
                if no_improve >= PATIENCE:
                    print(f"早停于 epoch {epoch+1} (连续{PATIENCE}轮pcap准确率未提升)")
                    break
        else:
            print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, 测试集评估失败")
    else:
        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, 无测试集，继续训练")
        # 无测试集时无法早停，但可以保存最佳训练损失模型（可选）
        if train_loss < best_test_acc:  # 复用best_test_acc作为最佳损失标记
            best_test_acc = train_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"早停于 epoch {epoch+1} (连续{PATIENCE}轮训练损失未下降)")
                break

# 加载最佳模型（基于测试集准确率或训练损失）
if best_state is None:
    print("未获得有效模型，退出")
    exit(1)

model.load_state_dict(best_state)
model.to(DEVICE)

# ==================== 9. 微调后最终评估 ====================
print("\n=== 微调后在测试pcap上的最终性能 ===")
if len(test_sequences) > 0:
    test_seq_probs_after, test_seq_true_after = evaluate_sequences(model, test_loader, DEVICE)
    if test_seq_probs_after.size > 0:
        test_seq_preds_after = np.argmax(test_seq_probs_after, axis=1)
        seq_acc_after = accuracy_score(test_seq_true_after, test_seq_preds_after)
        print(f"序列级准确率: {seq_acc_after:.4f}")
        
        pcap_preds_after, pcap_true_after = pcap_predict_vote(
            test_seq_probs_after, test_seq_to_pcap, test_pcap_labels)
        if len(pcap_true_after) > 0:
            pcap_acc_after = accuracy_score(pcap_true_after, pcap_preds_after)
            print(f"pcap级准确率: {pcap_acc_after:.4f}")
        
        print("\n【微调后序列级分类报告（测试集）】")
        report = classification_report(test_seq_true_after, test_seq_preds_after, target_names=class_names, digits=4, zero_division=0)
        print(report)
        
        cm_seq = confusion_matrix(test_seq_true_after, test_seq_preds_after)
        cm_seq_save = os.path.join(CONFUSION_MATRIX_DIR, "confusion_matrix_sequence_test.png")
        plot_confusion_matrix(cm_seq, class_names, cm_seq_save, "Test Set (Sequence-level)")
        
        if len(pcap_true_after) > 0:
            cm_pcap = confusion_matrix(pcap_true_after, pcap_preds_after)
            cm_pcap_save = os.path.join(CONFUSION_MATRIX_DIR, "confusion_matrix_pcap_test.png")
            plot_confusion_matrix(cm_pcap, class_names, cm_pcap_save, "Test Set (pcap-level)")
            
            csv_path = os.path.join(CONFUSION_MATRIX_DIR, "per_class_metrics_pcap_test.csv")
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['Class', 'Precision', 'Recall', 'F1-score', 'Support'])
                report_dict = classification_report(pcap_true_after, pcap_preds_after, target_names=class_names, output_dict=True, zero_division=0)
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
            print(f"pcap级指标已保存至 {csv_path}")

# ==================== 10. 保存最终模型 ====================
best_model_path = os.path.join(MODEL_SAVE_DIR, "hotspot_adapted_model.pth")
torch.save(best_state, best_model_path)
print(f"\n继续微调后的模型已保存至 {best_model_path}")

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

print("\n继续微调完成！")