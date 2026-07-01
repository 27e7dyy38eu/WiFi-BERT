#!/usr/bin/env python3
"""
batch_predict_probabilities.py
读取指定文件夹所有 pcap 文件，预测每个文件属于每个类别的概率，输出 CSV 和 Excel 表格。
用法：直接运行，配置参数在脚本开头。
"""

import os
import sys
import csv
import struct
import numpy as np
import joblib
import torch
import torch.nn as nn
from tqdm import tqdm
from collections import OrderedDict

# ==================== 配置（硬编码，请根据实际修改） ====================
INPUT_DIR = "test_pcaps"                # 待预测 pcap 文件夹
OUTPUT_CSV = "probability_table.csv"    # 输出 CSV 文件
OUTPUT_EXCEL = "probability_table.xlsx" # 输出 Excel 文件（可选，需要 openpyxl）
MODEL_TYPE = "logic"                    # "svm" 或 "logic"
MODEL_DIR = "."                         # 模型文件所在目录
BERT_MODEL_PATH = "model/best_model.pth"  # 预训练 BERT 模型路径

# 类别名称（请根据实际情况修改，或自动从标签映射推断）
CLASS_NAMES = ["Class0", "Class1", "Class2", "Class3", "Class4", "Class5", "Class6", "Class7"]
# =====================================================

# 以下参数必须与训练时一致
MAX_SEQ_LEN = 128
MAC_ADDR_LEN = 6
PAD_ID = 256
CLS_ID = 258
SEP_ID = 259
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 802.11 帧类型
TYPE_DATA = 2
SUBTYPE_QOS_DATA = 8
SUBTYPE_DATA = 0

# 分桶
LENGTH_BUCKETS = [
    0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
    1000, 1200, 1500, 2000, 3000
]
IAT_BUCKETS = [
    0, 100, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000,
    500000, 1000000, 2000000, 5000000, 10000000
]

# -------------------- PCAP 解析函数（与预处理相同） --------------------
def read_pcap_file(filename):
    with open(filename, 'rb') as f:
        magic_bytes = f.read(4)
        if len(magic_bytes) < 4:
            raise ValueError("PCAP 文件过短")
        magic = struct.unpack('<I', magic_bytes)[0]
        packets = []
        if magic == 0xa1b2c3d4 or magic == 0xd4c3b2a1:
            f.read(20)
            byte_order = '<' if magic == 0xa1b2c3d4 else '>'
            while True:
                pkt_header = f.read(16)
                if not pkt_header or len(pkt_header) < 16:
                    break
                ts_sec, ts_usec, incl_len, orig_len = struct.unpack(byte_order + 'IIII', pkt_header)
                packet_data = f.read(incl_len)
                packets.append({
                    'data': packet_data,
                    'ts_sec': ts_sec,
                    'ts_usec': ts_usec,
                    'incl_len': incl_len
                })
        else:
            raise ValueError("不支持的 pcap 格式")
        return packets

def parse_radiotap_header(data):
    if len(data) < 4:
        return 0
    radiotap_len = struct.unpack('<H', data[2:4])[0]
    return (radiotap_len + 3) & ~3

def is_80211_data_frame(fc1, fc2):
    frame_type = (fc1 >> 2) & 0x03
    subtype = (fc1 >> 4) & 0x0F
    return frame_type == TYPE_DATA and subtype in (SUBTYPE_DATA, SUBTYPE_QOS_DATA)

def extract_compact_header_from_80211(raw_header, to_ds, from_ds, qos_control_present):
    parts = []
    parts.append(raw_header[0:2])
    parts.append(raw_header[2:4])
    offset = 4
    offset += MAC_ADDR_LEN * 2
    if not (from_ds and to_ds):
        offset += MAC_ADDR_LEN
    if from_ds and to_ds:
        offset += MAC_ADDR_LEN
    seq_offset = offset
    if seq_offset + 2 > len(raw_header):
        return b''
    parts.append(raw_header[seq_offset:seq_offset+2])
    if qos_control_present:
        qos_offset = seq_offset + 2
        if qos_offset + 2 > len(raw_header):
            return b''
        parts.append(raw_header[qos_offset:qos_offset+2])
    return b''.join(parts)

def value_to_byte_bucket(value, buckets):
    if value < buckets[0]:
        return 0
    for i in range(1, len(buckets)):
        if value < buckets[i]:
            return i - 1
    return len(buckets) - 2

def extract_compact_headers_from_pcap(pcap_file):
    try:
        packets = read_pcap_file(pcap_file)
    except Exception as e:
        print(f"读取失败 {pcap_file}: {e}")
        return []
    headers_hex = []
    last_ts = 0
    for packet in packets:
        raw_data = packet['data']
        ts_usec_total = packet['ts_sec'] * 1_000_000 + packet['ts_usec']
        pkt_len = packet['incl_len']
        try:
            radiotap_len = parse_radiotap_header(raw_data)
            if len(raw_data) <= radiotap_len:
                continue
            ieee80211_frame = raw_data[radiotap_len:]
            if len(ieee80211_frame) < 10:
                continue
            fc1, fc2 = struct.unpack('BB', ieee80211_frame[0:2])
            if not is_80211_data_frame(fc1, fc2):
                continue
            to_ds = bool(fc1 & 0x01)
            from_ds = bool((fc1 >> 1) & 0x01)
            qos_control_present = bool(fc1 & 0x80)
            header_len = 24
            if from_ds and to_ds:
                header_len += MAC_ADDR_LEN
            if qos_control_present:
                header_len += 2
            if len(ieee80211_frame) < header_len:
                continue
            raw_header = ieee80211_frame[:header_len]
            compact_header = extract_compact_header_from_80211(raw_header, to_ds, from_ds, qos_control_present)
            if not compact_header:
                continue
            len_byte = value_to_byte_bucket(pkt_len, LENGTH_BUCKETS)
            iat_usec = ts_usec_total - last_ts if last_ts > 0 else 0
            iat_byte = value_to_byte_bucket(iat_usec, IAT_BUCKETS)
            metadata_bytes = bytes([len_byte, iat_byte])
            final_header = compact_header + metadata_bytes
            headers_hex.append(final_header.hex())
            last_ts = ts_usec_total
        except Exception:
            continue
    return headers_hex

def get_ds_type(hex_str):
    if len(hex_str) < 4:
        return 'other'
    prefix = hex_str[:4].lower()
    if prefix == '8841':
        return 'to_ds'
    elif prefix == '8842':
        return 'from_ds'
    else:
        return 'other'

def group_sessions(hex_headers):
    sessions = []
    i = 0
    n = len(hex_headers)
    while i < n:
        to_ds_batch = []
        while i < n and get_ds_type(hex_headers[i]) == 'to_ds':
            to_ds_batch.append(hex_headers[i])
            i += 1
        from_ds_batch = []
        while i < n and get_ds_type(hex_headers[i]) == 'from_ds':
            from_ds_batch.append(hex_headers[i])
            i += 1
        if to_ds_batch or from_ds_batch:
            sessions.append(to_ds_batch + from_ds_batch)
        while i < n and get_ds_type(hex_headers[i]) == 'other':
            i += 1
    return sessions

def split_hex_to_1byte(hex_str):
    return [hex_str[i:i+2] for i in range(0, len(hex_str), 2)]

def flatten_session(session_hex_list):
    flat = []
    for hex_str in session_hex_list:
        if len(hex_str) % 2 != 0:
            continue
        flat.extend(split_hex_to_1byte(hex_str))
    return flat

def hex_to_uint8(hex_str):
    try:
        v = int(hex_str, 16)
        return v if 0 <= v <= 255 else 257
    except:
        return 257

def convert_sessions_to_greedy_chunks(sessions_hex):
    all_chunks = []
    current_chunk = [CLS_ID]
    current_len = 1
    for session in sessions_hex:
        tokens = [hex_to_uint8(field) for field in flatten_session(session)]
        if not tokens:
            continue
        max_tokens_per_session = MAX_SEQ_LEN - 2
        if len(tokens) > max_tokens_per_session:
            tokens = tokens[:max_tokens_per_session]
        needed = len(tokens) + 1
        if current_len + needed <= MAX_SEQ_LEN:
            current_chunk.extend(tokens)
            current_chunk.append(SEP_ID)
            current_len += needed
        else:
            while len(current_chunk) < MAX_SEQ_LEN:
                current_chunk.append(PAD_ID)
            all_chunks.append(current_chunk)
            current_chunk = [CLS_ID] + tokens + [SEP_ID]
            current_len = 1 + len(tokens) + 1
    if len(current_chunk) > 1:
        while len(current_chunk) < MAX_SEQ_LEN:
            current_chunk.append(PAD_ID)
        all_chunks.append(current_chunk)
    return all_chunks

# -------------------- BERT 模型定义 --------------------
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
        q = self.query(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_size).transpose(1,2)
        k = self.key(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_size).transpose(1,2)
        v = self.value(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_size).transpose(1,2)
        attn_scores = torch.matmul(q, k.transpose(-1,-2)) * self.scale
        if attention_mask is not None:
            extended_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            extended_mask = (1.0 - extended_mask) * -1e4
            attn_scores += extended_mask
        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        context = torch.matmul(attn_probs, v)
        context = context.transpose(1,2).contiguous().view(batch_size, seq_len, hidden_size)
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
        self.mlm_layer_norm = nn.LayerNorm(config.HIDDEN_SIZE)
        self.gelu = nn.GELU()

def load_bert_model(model_path, device='cpu'):
    config = BERTConfig(
        VOCAB_SIZE=261,
        MAX_SEQ_LEN=MAX_SEQ_LEN,
        HIDDEN_SIZE=256,
        NUM_ATTENTION_HEADS=4,
        NUM_HIDDEN_LAYERS=4,
        INTERMEDIATE_SIZE=1024,
        DROPOUT=0.1
    )
    bert_mlm = BertForMLM(config)
    state_dict = torch.load(model_path, map_location='cpu')
    if 'bert.embeddings.word_embeddings.weight' in state_dict:
        bert_mlm.load_state_dict(state_dict)
    else:
        bert_mlm.bert.load_state_dict(state_dict)
    bert_mlm = bert_mlm.to(device)
    bert_mlm.eval()
    return bert_mlm.bert

def extract_pcap_features(pcap_path, bert_model):
    headers = extract_compact_headers_from_pcap(pcap_path)
    if not headers:
        return None
    sessions = group_sessions(headers)
    if not sessions:
        return None
    sequences = convert_sessions_to_greedy_chunks(sessions)
    if not sequences:
        return None
    seq_features = []
    for seq in sequences:
        if len(seq) < MAX_SEQ_LEN:
            seq = seq + [PAD_ID] * (MAX_SEQ_LEN - len(seq))
        else:
            seq = seq[:MAX_SEQ_LEN]
        input_ids = torch.tensor([seq], dtype=torch.long).to(DEVICE)
        attention_mask = (input_ids != PAD_ID).long()
        with torch.no_grad():
            seq_out = bert_model(input_ids, attention_mask)
            cls_vec = seq_out[0, 0, :].cpu().numpy()
        seq_features.append(cls_vec)
    pcap_feature = np.mean(seq_features, axis=0)
    return pcap_feature

# -------------------- 主程序 --------------------
def main():
    print(f"使用设备: {DEVICE}")
    print(f"输入文件夹: {INPUT_DIR}")
    if not os.path.isdir(INPUT_DIR):
        print(f"错误: 文件夹 {INPUT_DIR} 不存在")
        sys.exit(1)

    # 加载 BERT 模型
    print("加载 BERT 预训练模型...")
    bert_model = load_bert_model(BERT_MODEL_PATH, DEVICE)
    print("BERT 模型加载成功")

    # 加载分类器
    if MODEL_TYPE == "svm":
        scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        clf = joblib.load(os.path.join(MODEL_DIR, "final_model_svm.pkl"))
        print("SVM 模型加载成功")
    else:
        clf = joblib.load(os.path.join(MODEL_DIR, "final_model_logic.pkl"))
        print("逻辑回归模型加载成功")

    # 检查是否有 predict_proba 方法
    if not hasattr(clf, "predict_proba"):
        print("错误：当前分类器不支持概率输出。请使用逻辑回归或重新训练带 probability=True 的 SVM。")
        sys.exit(1)

    # 获取所有 pcap 文件
    pcap_files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.pcap') or f.endswith('.pcapng')]
    if not pcap_files:
        print("未找到任何 pcap 文件")
        sys.exit(1)
    print(f"找到 {len(pcap_files)} 个 pcap 文件，开始预测概率...")

    results = []  # 每个元素为 (filename, prob_array)
    for pcap_file in tqdm(pcap_files):
        full_path = os.path.join(INPUT_DIR, pcap_file)
        feat = extract_pcap_features(full_path, bert_model)
        if feat is None:
            probs = [float('nan')] * len(CLASS_NAMES)  # 无效文件填充 nan
        else:
            if MODEL_TYPE == "svm":
                feat = scaler.transform([feat])[0]
            # 获取概率 (shape: (1, n_classes))
            probs = clf.predict_proba([feat])[0].tolist()
        results.append((pcap_file, probs))

    # 写入 CSV
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ["filename"] + CLASS_NAMES
        writer.writerow(header)
        for fname, probs in results:
            row = [fname] + [f"{p:.6f}" for p in probs]
            writer.writerow(row)
    print(f"概率表格已保存为 {OUTPUT_CSV}")

    # 写入 Excel（可选）
    try:
        import openpyxl
        from openpyxl import Workbook
        wb = Workbook()
        ws = wb.active
        ws.title = "Probabilities"
        # 写入表头
        ws.append(["filename"] + CLASS_NAMES)
        for fname, probs in results:
            row = [fname] + probs
            ws.append(row)
        wb.save(OUTPUT_EXCEL)
        print(f"Excel 文件已保存为 {OUTPUT_EXCEL}")
    except ImportError:
        print("未安装 openpyxl，跳过 Excel 导出。")

    print("处理完成。")

if __name__ == "__main__":
    main()