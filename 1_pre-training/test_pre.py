#!/usr/bin/env python3
"""
train_bert_mlm_with_val.py (诊断版)

功能：
- 适配预处理后的 1 字节 token 数据（有效值 0~255，特殊 token 256~260）
- 仅使用 MLM 任务训练 BERT 模型
- 自动划分训练集和验证集（95% / 5%）
- 每个 epoch 后评估验证 loss
- 早停（patience=5）并保存最佳模型
- 记录训练 loss 和验证 loss 到 CSV 日志文件
- 增加数据诊断：统计有效 token 数量、打印样例
"""

import os
import json
import random
from datetime import datetime
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# ==================== 配置参数 ====================

# 特殊 token ID（必须与预处理脚本中的定义一致）
PAD_ID = 256   # [PAD]
UNK_ID = 257   # [UNK]
CLS_ID = 258   # [CLS]
SEP_ID = 259   # [SEP]
MASK_ID = 260  # [MASK]（新增，MLM 训练时引入）

# 词汇表大小：0~255 共 256 个真实字节值 + 5 个特殊 token = 261
VOCAB_SIZE = 261

DEFAULT_CONFIG = {
    "VOCAB_SIZE": VOCAB_SIZE,
    "MAX_SEQ_LEN": 128,
    "BATCH_SIZE": 256,
    "EPOCHS": 100,
    "LEARNING_RATE": 1e-4,
    "WARMUP_STEPS": 5000,
    "WEIGHT_DECAY": 0.01,
    "DROPOUT": 0.1,
    "HIDDEN_SIZE": 256,
    "NUM_ATTENTION_HEADS": 4,
    "NUM_HIDDEN_LAYERS": 4,
    "INTERMEDIATE_SIZE": 1024,
    "MASK_PROB": 0.15,
    "RANDOM_WORD_PROB": 0.1,
    "HIDDEN_ACT": "gelu",
    "VAL_SPLIT": 0.05,       # 验证集比例
    "EARLY_STOP_PATIENCE": 5 # 早停耐心值
}

config = DEFAULT_CONFIG.copy()

# ==================== 数据集类（仅 MLM，含诊断） ====================

class WiFiTrafficDataset(Dataset):
    def __init__(self, sequences: List[List[int]], max_seq_len: int = 128, name: str = ""):
        """
        sequences: 已经处理好 BERT 格式的 token 序列列表（每个序列长度为 max_seq_len）
                   包含 [CLS], [SEP], [PAD] 以及真实字段 token（0~255）
        name: 数据集名称（用于日志）
        """
        self.sequences = sequences
        self.max_seq_len = max_seq_len
        self.name = name
        self.pad_id = PAD_ID
        self.unk_id = UNK_ID
        self.cls_id = CLS_ID
        self.sep_id = SEP_ID
        self.mask_id = MASK_ID

        # 统计有效 token 比例（诊断）
        self._log_statistics()

    def _log_statistics(self):
        """打印数据集中有效 token（0~255）的平均数量"""
        total_valid = 0
        total_seq = len(self.sequences)
        for seq in self.sequences:
            valid = sum(1 for t in seq if t not in (self.pad_id, self.cls_id, self.sep_id, self.unk_id))
            total_valid += valid
        avg_valid = total_valid / total_seq if total_seq > 0 else 0
        print(f"[{self.name}] 平均每个序列包含 {avg_valid:.2f} 个有效 token (0~255)")
        if avg_valid < 5:
            print(f"⚠️ 警告: 有效 token 过少，MLM 任务可能无法有效学习！")

    def _create_mlm_task(self, tokens: List[int]) -> Tuple[List[int], List[int]]:
        """
        对输入的 token 序列（已包含 CLS/SEP/PAD 等）执行 MLM 随机掩码。
        注意：PAD、CLS、SEP、UNK 不会被掩码（标签为 -100 忽略）。
        """
        input_ids = []
        mlm_labels = []

        for token in tokens:
            # 特殊 token（包括 PAD, CLS, SEP）不参与掩码
            if token in (self.pad_id, self.cls_id, self.sep_id):
                input_ids.append(token)
                mlm_labels.append(-100)
                continue

            # 对于 UNK token 也不掩码
            if token == self.unk_id:
                input_ids.append(token)
                mlm_labels.append(-100)
                continue

            # 真实的字段 token（0~255）
            if random.random() < config["MASK_PROB"]:
                rand = random.random()
                if rand < 0.8:
                    input_ids.append(self.mask_id)          # 80% 替换为 [MASK]
                elif rand < 0.9:
                    # 10% 替换为随机 token（0~255）
                    random_token = random.randint(0, 255)
                    input_ids.append(random_token)
                else:
                    input_ids.append(token)                 # 10% 保持不变
                mlm_labels.append(token)                    # 标签始终为原 token
            else:
                input_ids.append(token)
                mlm_labels.append(-100)                     # 不预测

        return input_ids, mlm_labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        tokens = self.sequences[idx]
        assert len(tokens) == self.max_seq_len, f"序列长度 ({len(tokens)}) 不等于 {self.max_seq_len}"

        # 创建 MLM 任务（输入和标签）
        input_ids, mlm_labels = self._create_mlm_task(tokens)

        # 创建 attention mask（1 表示非 PAD）
        attention_mask = [1 if tid != self.pad_id else 0 for tid in input_ids]

        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'mlm_labels': torch.tensor(mlm_labels, dtype=torch.long)
        }


# ==================== BERT 模型定义（仅 MLM） ====================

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


class BertForMLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bert = BertModel(config)
        self.mlm_classifier = nn.Linear(config.HIDDEN_SIZE, config.VOCAB_SIZE)
        self.mlm_layer_norm = nn.LayerNorm(config.HIDDEN_SIZE, eps=1e-12)
        self.gelu = nn.GELU()

    def forward(self, input_ids, attention_mask=None, mlm_labels=None):
        sequence_output = self.bert(input_ids, attention_mask)
        mlm_hidden = self.mlm_layer_norm(sequence_output)
        mlm_logits = self.mlm_classifier(mlm_hidden)

        output = {'mlm_logits': mlm_logits}

        if mlm_labels is not None:
            mlm_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            mlm_loss = mlm_loss_fn(mlm_logits.view(-1, mlm_logits.size(-1)), mlm_labels.view(-1))
            output['mlm_loss'] = mlm_loss
            output['loss'] = mlm_loss

        return output


# ==================== 数据加载与分割 ====================

def load_data(data_dir="pre/data"):
    """加载预处理输出的 tokens.json（已固定长度序列）"""
    tokens_file = os.path.join(data_dir, "tokens.json")
    if not os.path.exists(tokens_file):
        raise FileNotFoundError(f"未找到 token 文件: {tokens_file}")

    with open(tokens_file, 'r', encoding='utf-8') as f:
        sequences = json.load(f)

    print(f"成功加载 {len(sequences)} 个序列，每个序列长度应为 {config['MAX_SEQ_LEN']}")
    # 可选检查长度
    for i, seq in enumerate(sequences[:5]):
        if len(seq) != config["MAX_SEQ_LEN"]:
            print(f"⚠️ 警告: 序列 {i} 长度 {len(seq)} 不等于 {config['MAX_SEQ_LEN']}")
    return sequences


def split_train_val(sequences, val_ratio=0.05, random_seed=42):
    """将序列划分为训练集和验证集"""
    train_seqs, val_seqs = train_test_split(sequences, test_size=val_ratio, random_state=random_seed)
    print(f"划分数据集: 训练集 {len(train_seqs)} 条, 验证集 {len(val_seqs)} 条")
    return train_seqs, val_seqs


# ==================== 验证函数（含诊断） ====================

@torch.no_grad()
def evaluate(model, dataloader, device):
    """在验证集上计算平均 MLM loss，并打印每个序列的平均预测 token 数"""
    model.eval()
    total_loss = 0.0
    total_pred_tokens = 0
    total_batches = 0
    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        mlm_labels = batch['mlm_labels'].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mlm_labels=mlm_labels
        )
        total_loss += outputs['loss'].item()
        # 统计非 -100 标签的数量
        total_pred_tokens += (mlm_labels != -100).sum().item()
        total_batches += 1

    avg_loss = total_loss / len(dataloader)
    avg_pred_per_seq = total_pred_tokens / len(dataloader.dataset)
    print(f"验证集评估: 平均每序列 {avg_pred_per_seq:.2f} 个预测 token (期望 ~{int(config['MAX_SEQ_LEN'] * config['MASK_PROB'] * 0.8)})")
    if avg_pred_per_seq < 5:
        print("⚠️ 警告: 预测 token 过少，MLM loss 可能不可靠")
    model.train()
    return avg_loss


# ==================== 主函数 ====================

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载数据（默认目录为 data，也可改为 data）
    sequences = load_data("data")  # 根据实际情况修改路径

    # 划分训练/验证集
    train_seqs, val_seqs = split_train_val(sequences, val_ratio=config["VAL_SPLIT"])

    # 创建数据集和数据加载器（带名称以便诊断）
    train_dataset = WiFiTrafficDataset(train_seqs, max_seq_len=config["MAX_SEQ_LEN"], name="Train")
    val_dataset = WiFiTrafficDataset(val_seqs, max_seq_len=config["MAX_SEQ_LEN"], name="Val")

    train_loader = DataLoader(train_dataset, batch_size=config["BATCH_SIZE"], shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config["BATCH_SIZE"], shuffle=False, num_workers=0, pin_memory=True)

    # 打印一个 batch 的样例，检查标签分布
    print("\n--- 诊断: 打印第一个 batch 的样例 ---")
    sample_batch = next(iter(train_loader))
    print("样例 input_ids (前50个):", sample_batch['input_ids'][0][:50].tolist())
    print("样例 mlm_labels (前50个):", sample_batch['mlm_labels'][0][:50].tolist())
    non_ignore = (sample_batch['mlm_labels'][0] != -100).sum().item()
    print(f"该序列中非忽略标签数量: {non_ignore}")
    if non_ignore < 5:
        print("⚠️ 严重警告: 每个序列需要预测的 token 极少，MLM 预训练可能无效！")
    print("-------------------------------------\n")

    # 模型配置
    model_config = BERTConfig(**config)
    model = BertForMLM(model_config).to(device)

    # 优化器与学习率调度
    optimizer = AdamW(model.parameters(), lr=config["LEARNING_RATE"], weight_decay=config["WEIGHT_DECAY"])
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=config["WARMUP_STEPS"], T_mult=1)

    # 创建日志目录
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"train_log_{timestamp}.csv")

    with open(log_file, 'w') as f:
        f.write("epoch,train_mlm_loss,val_mlm_loss\n")

    # 模型保存目录
    save_dir = "model"
    os.makedirs(save_dir, exist_ok=True)

    # 早停相关变量
    best_val_loss = float('inf')
    patience_counter = 0
    best_epoch = 0

    # 训练
    print(f"开始预训练（仅 MLM）")
    print(f"训练批次: {len(train_loader)}, 验证批次: {len(val_loader)}")
    model.train()

    for epoch in range(config["EPOCHS"]):
        total_mlm_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config['EPOCHS']}")

        for step, batch in enumerate(progress_bar):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            mlm_labels = batch['mlm_labels'].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                mlm_labels=mlm_labels
            )

            loss = outputs['loss']
            mlm_loss = outputs['mlm_loss'].item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_mlm_loss += mlm_loss

            if (step + 1) % 50 == 0:
                avg_mlm = total_mlm_loss / (step + 1)
                progress_bar.set_postfix(train_mlm_loss=avg_mlm)

        avg_train_loss = total_mlm_loss / len(train_loader)

        # 验证（自动打印诊断信息）
        avg_val_loss = evaluate(model, val_loader, device)

        # 记录日志
        with open(log_file, 'a') as f:
            f.write(f"{epoch + 1},{avg_train_loss:.6f},{avg_val_loss:.6f}\n")

        print(f"Epoch {epoch + 1} | Train MLM Loss: {avg_train_loss:.6f} | Val MLM Loss: {avg_val_loss:.6f}")

        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            patience_counter = 0
            best_model_path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), best_model_path)
            print(f"✨ 发现新的最佳模型 (epoch {best_epoch}, val_loss={best_val_loss:.6f})，已保存")
        else:
            patience_counter += 1
            print(f"  验证 loss 未改善，耐心计数器: {patience_counter}/{config['EARLY_STOP_PATIENCE']}")

        # 每隔 10 个 epoch 保存一个中间 checkpoint
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(save_dir, f"model_epoch_{epoch + 1}.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"💾 中间模型已保存至: {checkpoint_path}")

        # 早停判断
        if patience_counter >= config["EARLY_STOP_PATIENCE"]:
            print(f"⏹️ 早停触发！验证 loss 连续 {config['EARLY_STOP_PATIENCE']} 个 epoch 未下降。最佳 epoch: {best_epoch}")
            break

    print(f"✅ 训练完成！最佳模型 (epoch {best_epoch}) 验证 loss = {best_val_loss:.6f}")
    print(f"   日志已保存至: {log_file}")


if __name__ == "__main__":
    main()