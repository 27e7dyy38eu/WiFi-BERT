#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wi-Fi 流量分类微调脚本（端到端 + 两层分类头）
- 适配 2 字节 token
- 5 折交叉验证，输出每个 fold 的混淆矩阵和总体混淆矩阵
- 最终全量训练并保存模型
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from collections import defaultdict

# ==================== 配置参数 ====================
DATA_DIR = "processed_sequences"  # 预处理脚本输出目录
PRETRAINED_MODEL_PATH = "model/best_model.pth"  # 2字节预训练模型路径
MODEL_SAVE_DIR = "finetuned_models"  # 微调模型保存目录
CONFUSION_MATRIX_DIR = "confusion_matrices"  # 混淆矩阵图片保存目录

BATCH_SIZE = 64
MAX_SEQ_LEN = 128
EPOCHS = 10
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

# 分类头超参数
CLS_HEAD_HIDDEN = 128

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"使用设备: {DEVICE}")

# 创建目录
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(CONFUSION_MATRIX_DIR, exist_ok=True)


# ==================== 1. 加载数据 ====================
def load_pcap_data(data_dir):
    pcap_sequences = []
    pcap_labels = []
    pcap_names = []
    files = [f for f in os.listdir(data_dir) if
             f.endswith('.json') and f not in ('metadata.json', 'label_map.json', 'class_summary.json')]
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

# 获取类别名称（从 label_map.json 中读取，如果没有则用索引）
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


def pcap_predict(seq_probs, seq_to_pcap_idx, pcap_ids, all_pcap_labels):
    if seq_probs.size == 0:
        return np.array([]), np.array([])
    pcap_preds = []
    pcap_true = []
    pcap_prob_dict = defaultdict(list)
    for i, pcap_local_idx in enumerate(seq_to_pcap_idx):
        pcap_prob_dict[pcap_local_idx].append(seq_probs[i])
    for pcap_local_idx, prob_list in pcap_prob_dict.items():
        avg_prob = np.mean(prob_list, axis=0)
        pred = np.argmax(avg_prob)
        pcap_preds.append(pred)
        pcap_global_idx = pcap_ids[pcap_local_idx]
        pcap_true.append(all_pcap_labels[pcap_global_idx])
    return np.array(pcap_preds), np.array(pcap_true)


def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    """绘制混淆矩阵并保存图片"""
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


# ==================== 5. 5折交叉验证 ====================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pcap_indices = np.arange(num_pcaps)
fold_results = []
all_val_true = []  # 用于收集所有折的验证集真实标签
all_val_pred = []  # 用于收集所有折的验证集预测标签

for fold, (train_pcap_idx, val_pcap_idx) in enumerate(skf.split(pcap_indices, pcap_labels)):
    print(f"\n========== Fold {fold + 1} ==========")

    # 构建训练集序列
    train_sequences = []
    train_seq_labels = []
    seq_to_pcap_train = []
    for local_idx, pcap_id in enumerate(train_pcap_idx):
        for seq in pcap_sequences[pcap_id]:
            train_sequences.append(seq)
            train_seq_labels.append(pcap_labels[pcap_id])
            seq_to_pcap_train.append(local_idx)

    # 构建验证集序列
    val_sequences = []
    val_seq_labels = []
    seq_to_pcap_val = []
    for local_idx, pcap_id in enumerate(val_pcap_idx):
        for seq in pcap_sequences[pcap_id]:
            val_sequences.append(seq)
            val_seq_labels.append(pcap_labels[pcap_id])
            seq_to_pcap_val.append(local_idx)

    print(f"训练序列数: {len(train_sequences)}, 验证序列数: {len(val_sequences)}")
    if len(train_sequences) == 0 or len(val_sequences) == 0:
        print(f"警告: 跳过此折，因为序列数为零")
        continue

    train_dataset = SequenceDataset(train_sequences, train_seq_labels)
    val_dataset = SequenceDataset(val_sequences, val_seq_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 初始化模型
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

    # 加载预训练权重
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

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=WARMUP_STEPS, T_mult=1)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0
    best_state = None
    patience = 5
    no_improve = 0

    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        if np.isnan(train_loss):
            print(f"训练损失为 NaN，停止训练")
            break
        scheduler.step()

        # 验证（pcap 级）
        val_probs, _ = evaluate_sequences(model, val_loader, DEVICE)
        if val_probs.size == 0:
            print("验证集为空，跳过评估")
            continue
        val_preds, val_true = pcap_predict(val_probs, seq_to_pcap_val, val_pcap_idx, pcap_labels)
        if len(val_true) == 0:
            print("pcap 级聚合后为空，跳过评估")
            continue
        val_acc = accuracy_score(val_true, val_preds)
        print(f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, val_pcap_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    if best_state is None:
        print("没有获得有效模型，跳过此折")
        continue

    # 保存该折的最佳模型
    model_path = os.path.join(MODEL_SAVE_DIR, f"best_model_fold_{fold + 1}.pth")
    torch.save(best_state, model_path)
    print(f"Fold {fold + 1} 最佳模型已保存至 {model_path}")

    # 评估最终模型在验证集上的性能
    model.load_state_dict(best_state)
    model.to(DEVICE)
    val_probs, _ = evaluate_sequences(model, val_loader, DEVICE)
    val_preds, val_true = pcap_predict(val_probs, seq_to_pcap_val, val_pcap_idx, pcap_labels)
    if len(val_true) == 0:
        print("无法计算指标，跳过")
        continue
    acc = accuracy_score(val_true, val_preds)
    f1 = f1_score(val_true, val_preds, average='macro')
    prec = precision_score(val_true, val_preds, average='macro', zero_division=0)
    rec = recall_score(val_true, val_preds, average='macro', zero_division=0)

    # ----- 新增：输出混淆矩阵 -----
    cm = confusion_matrix(val_true, val_preds)
    print(f"\nFold {fold + 1} Confusion Matrix (counts):")
    print(cm)
    # 保存混淆矩阵图片
    cm_save_path = os.path.join(CONFUSION_MATRIX_DIR, f"confusion_matrix_fold_{fold + 1}.png")
    plot_confusion_matrix(cm, class_names, cm_save_path, title=f"Fold {fold + 1} Confusion Matrix")

    # 收集所有折的结果用于总体混淆矩阵
    all_val_true.extend(val_true.tolist())
    all_val_pred.extend(val_preds.tolist())

    fold_results.append({
        "fold": fold + 1,
        "accuracy": float(acc),
        "f1_macro": float(f1),
        "precision_macro": float(prec),
        "recall_macro": float(rec),
        "model_path": model_path
    })
    print(f"Fold {fold + 1} 最终结果: Acc={acc:.4f}, F1={f1:.4f}, Prec={prec:.4f}, Rec={rec:.4f}")

# ==================== 6. 总体混淆矩阵（所有折的验证集合并） ====================
if len(all_val_true) > 0:
    cm_total = confusion_matrix(all_val_true, all_val_pred)
    print("\n=== Overall Confusion Matrix (All Folds Validation Sets) ===")
    print("Counts:")
    print(cm_total)
    # 归一化
    cm_total_norm = cm_total.astype('float') / cm_total.sum(axis=1, keepdims=True)
    cm_total_norm = np.nan_to_num(cm_total_norm)
    print("\nNormalized (row-wise):")
    np.set_printoptions(precision=3, suppress=True)
    print(cm_total_norm)

    # 保存总体混淆矩阵图片
    cm_total_save_path = os.path.join(CONFUSION_MATRIX_DIR, "confusion_matrix_all_folds.png")
    plot_confusion_matrix(cm_total, class_names, cm_total_save_path,
                          title="Overall Confusion Matrix (5-Fold CV)")

    cm_norm_save_path = os.path.join(CONFUSION_MATRIX_DIR, "confusion_matrix_all_folds_norm.png")
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_total_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title("Overall Normalized Confusion Matrix (5-Fold CV)")
    plt.tight_layout()
    plt.savefig(cm_norm_save_path, dpi=300)
    plt.close()
    print(f"归一化总体混淆矩阵已保存: {cm_norm_save_path}")
else:
    print("没有收集到任何验证集预测，无法绘制总体混淆矩阵。")

# ==================== 7. 交叉验证结果汇总 ====================
if len(fold_results) == 0:
    print("没有完成任何有效的交叉验证折，请检查数据。")
    exit(0)

overall = {
    "accuracy": np.mean([r["accuracy"] for r in fold_results]),
    "accuracy_std": np.std([r["accuracy"] for r in fold_results]),
    "f1_macro": np.mean([r["f1_macro"] for r in fold_results]),
    "f1_macro_std": np.std([r["f1_macro"] for r in fold_results]),
    "precision_macro": np.mean([r["precision_macro"] for r in fold_results]),
    "precision_macro_std": np.std([r["precision_macro"] for r in fold_results]),
    "recall_macro": np.mean([r["recall_macro"] for r in fold_results]),
    "recall_macro_std": np.std([r["recall_macro"] for r in fold_results]),
}
print("\n=== 5 折交叉验证最终结果 ===")
for k in ["accuracy", "f1_macro", "precision_macro", "recall_macro"]:
    print(f"{k}: {overall[k]:.4f} ± {overall[k + '_std']:.4f}")

# 保存交叉验证结果 JSON
output = {
    "classifier": "BERT+TwoLayerMLP",
    "data_dir": DATA_DIR,
    "pretrained_model": PRETRAINED_MODEL_PATH,
    "fold_results": fold_results,
    "overall": overall
}
with open("finetune_results_2layer.json", "w") as f:
    json.dump(output, f, indent=2)
print("交叉验证结果已保存到 finetune_results_2layer.json")

# ==================== 8. 最终全量训练（可选，用于保存最终模型） ====================
print("\n========== 训练最终模型（全部数据） ==========")
all_sequences = []
all_seq_labels = []
for pcap_id in range(num_pcaps):
    for seq in pcap_sequences[pcap_id]:
        all_sequences.append(seq)
        all_seq_labels.append(pcap_labels[pcap_id])
print(f"总序列数: {len(all_sequences)}")

final_dataset = SequenceDataset(all_sequences, all_seq_labels)
final_loader = DataLoader(final_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

config = BERTConfig(
    VOCAB_SIZE=VOCAB_SIZE,
    MAX_SEQ_LEN=MAX_SEQ_LEN,
    HIDDEN_SIZE=HIDDEN_SIZE,
    NUM_ATTENTION_HEADS=NUM_ATTENTION_HEADS,
    NUM_HIDDEN_LAYERS=NUM_HIDDEN_LAYERS,
    INTERMEDIATE_SIZE=INTERMEDIATE_SIZE,
    DROPOUT=DROPOUT
)
final_model = BertForSequenceClassification(config, num_classes, CLS_HEAD_HIDDEN).to(DEVICE)

pretrained = torch.load(PRETRAINED_MODEL_PATH, map_location='cpu')
bert_state = {}
for k, v in pretrained.items():
    if k.startswith('bert.'):
        bert_state[k[5:]] = v
if bert_state:
    final_model.bert.load_state_dict(bert_state, strict=False)
    print("预训练权重加载成功")
else:
    final_model.bert.load_state_dict(pretrained, strict=False)
    print("预训练权重加载成功（直接）")

optimizer = AdamW(final_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=WARMUP_STEPS, T_mult=1)
criterion = nn.CrossEntropyLoss()

best_final_loss = float('inf')
best_final_state = None
patience = 5
no_improve = 0

for epoch in range(EPOCHS):
    train_loss = train_epoch(final_model, final_loader, optimizer, criterion, DEVICE)
    if np.isnan(train_loss):
        print("训练损失为 NaN，停止")
        break
    scheduler.step()
    print(f"Epoch {epoch + 1}: train_loss={train_loss:.4f}")

    if train_loss < best_final_loss:
        best_final_loss = train_loss
        best_final_state = {k: v.cpu().clone() for k, v in final_model.state_dict().items()}
        no_improve = 0
    else:
        no_improve += 1
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

if best_final_state:
    final_model_path = os.path.join(MODEL_SAVE_DIR, "final_model.pth")
    torch.save(best_final_state, final_model_path)
    print(f"最终模型已保存至 {final_model_path}")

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
else:
    print("未获得有效最终模型")

print("\n全部完成！")