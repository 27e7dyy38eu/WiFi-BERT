import os
import sys
import json
import csv
import struct
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from collections import defaultdict

# setting
INPUT_DIR = "test_pcap"
OUTPUT_CSV = "prediction_results.csv"
MODEL_PATH = "model/best_model.pth"
LABEL_MAP_PATH = "label_map.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_SEQ_LEN = 128
MAC_ADDR_LEN = 6

TYPE_DATA = 2
SUBTYPE_QOS_DATA = 8
SUBTYPE_DATA = 0

LENGTH_BUCKETS = [
    0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
    1000, 1200, 1500, 2000, 3000
]
IAT_BUCKETS = [
    0, 100, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000,
    500000, 1000000, 2000000, 5000000, 10000000
]

PAD_ID = 65536
UNK_ID = 65537
CLS_ID = 65538
SEP_ID = 65539

VOCAB_SIZE = 65541
HIDDEN_SIZE = 256
NUM_ATTENTION_HEADS = 4
NUM_HIDDEN_LAYERS = 4
INTERMEDIATE_SIZE = 1024
DROPOUT = 0.1
CLS_HEAD_HIDDEN = 128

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
    parts.append(raw_header[seq_offset:seq_offset + 2])
    if qos_control_present:
        qos_offset = seq_offset + 2
        if qos_offset + 2 > len(raw_header):
            return b''
        parts.append(raw_header[qos_offset:qos_offset + 2])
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
        print(f"  读取失败: {e}")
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

def split_hex_to_2byte(hex_str):
    tokens = []
    length = len(hex_str)
    for i in range(0, length - (length % 4), 4):
        tokens.append(hex_str[i:i + 4])
    if length % 4 != 0:
        print(f"警告: hex 字符串长度 {length} 不是 4 的倍数，丢弃最后 {length % 4} 个字符")
    return tokens

def flatten_session(session_hex_list):
    flat = []
    for hex_str in session_hex_list:
        if len(hex_str) % 2 != 0:
            continue
        flat.extend(split_hex_to_2byte(hex_str))
    return flat

def hex_to_uint16(hex_str):
    try:
        if len(hex_str) == 4:
            v = int(hex_str, 16)
            return v if 0 <= v <= 65535 else UNK_ID
        else:
            return UNK_ID
    except:
        return UNK_ID

def convert_sessions_to_greedy_chunks(sessions_hex):
    all_chunks = []
    current_chunk = [CLS_ID]
    current_len = 1
    for session in sessions_hex:
        tokens = [hex_to_uint16(field) for field in flatten_session(session)]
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


def extract_pcap_sequences(pcap_path):
    headers = extract_compact_headers_from_pcap(pcap_path)
    if not headers:
        return None
    sessions = group_sessions(headers)
    if not sessions:
        return None
    sequences = convert_sessions_to_greedy_chunks(sessions)
    return sequences

def predict_pcap(model, sequences, device, batch_size=64):
    if not sequences:
        return None, None
    padded_seqs = []
    for seq in sequences:
        if len(seq) < MAX_SEQ_LEN:
            seq = seq + [PAD_ID] * (MAX_SEQ_LEN - len(seq))
        else:
            seq = seq[:MAX_SEQ_LEN]
        padded_seqs.append(seq)

    all_probs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(padded_seqs), batch_size):
            batch = padded_seqs[i:i + batch_size]
            input_ids = torch.tensor(batch, dtype=torch.long).to(device)
            attention_mask = (input_ids != PAD_ID).long()
            logits = model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
    all_probs = np.vstack(all_probs)
    avg_prob = np.mean(all_probs, axis=0)
    pred_label = int(np.argmax(avg_prob))
    return pred_label, avg_prob.tolist()

def main():
    print(f"使用设备: {DEVICE}")
    print(f"输入文件夹: {INPUT_DIR}")
    if not os.path.isdir(INPUT_DIR):
        print(f"错误: 文件夹 {INPUT_DIR} 不存在")
        sys.exit(1)

    if not os.path.exists(LABEL_MAP_PATH):
        print(f"错误: 找不到标签映射文件 {LABEL_MAP_PATH}")
        sys.exit(1)
    with open(LABEL_MAP_PATH, 'r') as f:
        label_map = json.load(f)  # {"app_name": index}
    idx_to_name = {v: k for k, v in label_map.items()}
    num_classes = len(label_map)
    class_names = [idx_to_name[i] for i in sorted(idx_to_name.keys())]
    print(f"加载标签映射，共 {num_classes} 个类别: {class_names}")

    if not os.path.exists(MODEL_PATH):
        print(f"错误: 模型文件不存在 {MODEL_PATH}")
        sys.exit(1)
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
    state_dict = torch.load(MODEL_PATH, map_location='cpu')
    model.load_state_dict(state_dict)
    print("微调模型加载成功")

    pcap_files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.pcap') or f.endswith('.pcapng')]
    if not pcap_files:
        print("未找到任何 pcap 文件")
        sys.exit(1)
    print(f"找到 {len(pcap_files)} 个 pcap 文件，开始预测...")

    results = []
    for pcap_file in tqdm(pcap_files):
        full_path = os.path.join(INPUT_DIR, pcap_file)
        sequences = extract_pcap_sequences(full_path)
        if sequences is None:
            pred_app = "Error"
            prob_dict = {name: float('nan') for name in class_names}
        else:
            pred_label, probs = predict_pcap(model, sequences, DEVICE)
            if pred_label is None:
                pred_app = "Error"
                prob_dict = {name: float('nan') for name in class_names}
            else:
                pred_app = idx_to_name[pred_label]
                prob_dict = {class_names[i]: probs[i] for i in range(num_classes)}
        results.append((pcap_file, pred_app, prob_dict))

    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        header = ["filename", "predicted_app"] + class_names
        writer.writerow(header)
        for fname, pred_app, prob_dict in results:
            row = [fname, pred_app] + [f"{prob_dict[name]:.6f}" for name in class_names]
            writer.writerow(row)
    print(f"预测完成，结果已保存到 {OUTPUT_CSV}")
    valid = [r[1] for r in results if r[1] != "Error"]
    print(f"成功预测 {len(valid)} / {len(results)} 个文件")


if __name__ == "__main__":
    main()