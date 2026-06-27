import os
import json
import struct
from pathlib import Path
from typing import List

# setting
INPUT_ROOT = Path("data/pcap")
OUTPUT_DIR = Path("data")
LABEL_MAP_FILE = "label_map.json"

MAX_SEQ_LEN = 256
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

PAD_ID = 65536   # [PAD]
UNK_ID = 65537   # [UNK]
CLS_ID = 65538   # [CLS]
SEP_ID = 65539   # [SEP]

def read_pcap_file(filename):
    with open(filename, 'rb') as f:
        magic_bytes = f.read(4)
        if len(magic_bytes) < 4:
            raise ValueError("PCAP 文件过短")
        magic = struct.unpack('<I', magic_bytes)[0]
        packets = []
        if magic == 0xa1b2c3d4 or magic == 0xd4c3b2a1:
            f.read(20)  # skip global header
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
            raise ValueError(f"不支持的 pcap 格式: {filename}")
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
        tokens.append(hex_str[i:i+4])
    if length % 4 != 0:
        print(f"警告: hex 字符串长度 {length} 不是 4 的倍数，丢弃最后 {length % 4} 个字符")
    return tokens

def flatten_session(session_hex_list):
    flat = []
    for hex_str in session_hex_list:
        if len(hex_str) % 2 != 0:
            print(f"跳过无效长度帧: {len(hex_str)} 字符")
            continue
        flat.extend(split_hex_to_2byte(hex_str))
    return flat

def hex_to_uint16(hex_str):
    try:
        if len(hex_str) == 4:
            value = int(hex_str, 16)
            if 0 <= value <= 65535:
                return value
            else:
                return UNK_ID
        else:
            return UNK_ID
    except Exception:
        return UNK_ID

def convert_sessions_to_greedy_chunks(sessions_hex):
    all_chunks = []
    current_chunk = [CLS_ID]
    current_length = 1
    pending_tokens = []

    def token_generator():
        for session in sessions_hex:
            tokens = []
            for field in flatten_session(session):
                num = hex_to_uint16(field)
                tokens.append(num)
            yield tokens

    session_iter = token_generator()

    def try_append_tokens(tokens):
        nonlocal current_chunk, current_length
        if not tokens:
            return True
        needed = len(tokens) + 1
        if current_length + needed <= MAX_SEQ_LEN:
            current_chunk.extend(tokens)
            current_chunk.append(SEP_ID)
            current_length += needed
            return True
        else:
            remaining_capacity = MAX_SEQ_LEN - current_length
            if remaining_capacity < 2:
                return False
            max_tokens_to_put = remaining_capacity - 1
            if max_tokens_to_put <= 0:
                return False
            put_tokens = tokens[:max_tokens_to_put]
            remain_tokens = tokens[max_tokens_to_put:]
            current_chunk.extend(put_tokens)
            current_chunk.append(SEP_ID)
            current_length += len(put_tokens) + 1
            if remain_tokens:
                return remain_tokens
            return True

    for tokens in session_iter:
        while pending_tokens:
            result = try_append_tokens(pending_tokens)
            if result is True:
                pending_tokens = []
                break
            elif isinstance(result, list):
                pending_tokens = result
                while len(current_chunk) < MAX_SEQ_LEN:
                    current_chunk.append(PAD_ID)
                all_chunks.append(current_chunk)
                current_chunk = [CLS_ID]
                current_length = 1
                continue
            else:
                while len(current_chunk) < MAX_SEQ_LEN:
                    current_chunk.append(PAD_ID)
                all_chunks.append(current_chunk)
                current_chunk = [CLS_ID]
                current_length = 1
                continue

        result = try_append_tokens(tokens)
        if result is True:
            continue
        elif isinstance(result, list):
            pending_tokens = result
            while len(current_chunk) < MAX_SEQ_LEN:
                current_chunk.append(PAD_ID)
            all_chunks.append(current_chunk)
            current_chunk = [CLS_ID]
            current_length = 1
            continue
        else:
            while len(current_chunk) < MAX_SEQ_LEN:
                current_chunk.append(PAD_ID)
            all_chunks.append(current_chunk)
            current_chunk = [CLS_ID]
            current_length = 1
            if len(tokens) > MAX_SEQ_LEN - 2:
                max_tokens_per_seq = MAX_SEQ_LEN - 2
                for i in range(0, len(tokens), max_tokens_per_seq):
                    fragment = tokens[i:i+max_tokens_per_seq]
                    new_chunk = [CLS_ID] + fragment + [SEP_ID]
                    while len(new_chunk) < MAX_SEQ_LEN:
                        new_chunk.append(PAD_ID)
                    all_chunks.append(new_chunk)
                current_chunk = [CLS_ID]
                current_length = 1
                pending_tokens = []
                continue
            else:
                result2 = try_append_tokens(tokens)
                if result2 is True:
                    continue
                else:
                    max_tokens_per_seq = MAX_SEQ_LEN - 2
                    truncated = tokens[:max_tokens_per_seq]
                    current_chunk.extend(truncated)
                    current_chunk.append(SEP_ID)
                    current_length = 1 + len(truncated) + 1
                    if len(tokens) > max_tokens_per_seq:
                        print(f"会话过长且无法分割，丢弃超出部分 ({len(tokens)-max_tokens_per_seq} tokens)")
                    continue

    if pending_tokens:
        if current_length + len(pending_tokens) + 1 <= MAX_SEQ_LEN:
            current_chunk.extend(pending_tokens)
            current_chunk.append(SEP_ID)
        else:
            while len(current_chunk) < MAX_SEQ_LEN:
                current_chunk.append(PAD_ID)
            all_chunks.append(current_chunk)
            current_chunk = [CLS_ID] + pending_tokens + [SEP_ID]
        current_length = len(current_chunk)

    if len(current_chunk) > 1:
        while len(current_chunk) < MAX_SEQ_LEN:
            current_chunk.append(PAD_ID)
        all_chunks.append(current_chunk)
    print(f"共生成 {len(all_chunks)} 个序列")
    return all_chunks

def process_pcap_file(pcap_path: Path, label: int, output_dir: Path) -> dict:
    print(f"处理: {pcap_path.name}")
    headers = extract_compact_headers_from_pcap(str(pcap_path))
    if not headers:
        print(f"警告: 未提取到任何数据帧")
        return None
    sessions = group_sessions(headers)
    if not sessions:
        print(f"警告: 未形成任何会话")
        return None
    sequences = convert_sessions_to_greedy_chunks(sessions)
    if not sequences:
        print(f"警告: 未生成任何序列")
        return None

    out_file = output_dir / f"{pcap_path.stem}.json"
    with open(out_file, 'w') as f:
        json.dump({
            "label": label,
            "sequences": sequences
        }, f, indent=1)
    return {
        "pcap": str(pcap_path),
        "label": label,
        "seq_file": str(out_file),
        "num_sequences": len(sequences)
    }

def main():
    print("=== 微调数据预处理（2字节 token，与预训练分割逻辑一致）===")
    print(f"输入根目录: {INPUT_ROOT}")
    print(f"输出目录: {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not INPUT_ROOT.exists():
        print(f"错误: 输入目录不存在: {INPUT_ROOT}")
        return
    if not INPUT_ROOT.is_dir():
        print(f"错误: 输入路径不是目录: {INPUT_ROOT}")
        return
    class_dirs = [d for d in INPUT_ROOT.iterdir() if d.is_dir()]
    if not class_dirs:
        print(f"错误: 在 {INPUT_ROOT} 下未找到子文件夹")
        return
    class_names = sorted([d.name for d in class_dirs])
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    idx_to_name = {idx: name for name, idx in label_to_idx.items()}  # 反向映射

    label_map_path = OUTPUT_DIR / LABEL_MAP_FILE
    with open(label_map_path, 'w') as f:
        json.dump(label_to_idx, f, indent=2)
    print(f"类别映射已保存: {label_map_path}")
    print(f"类别: {class_names}")
    metadata = []
    class_seq_count = {idx: 0 for idx in range(len(class_names))}
    for class_dir in class_dirs:
        label_name = class_dir.name
        label_idx = label_to_idx[label_name]
        pcap_files = list(class_dir.glob("*.pcap")) + list(class_dir.glob("*.pcapng"))
        if not pcap_files:
            print(f"警告: 文件夹 {label_name} 中没有 pcap 文件")
            continue
        print(f"\n处理类别 '{label_name}' (索引 {label_idx}), 共 {len(pcap_files)} 个文件")
        for pcap_file in pcap_files:
            result = process_pcap_file(pcap_file, label_idx, OUTPUT_DIR)
            if result:
                metadata.append(result)
                class_seq_count[label_idx] += result['num_sequences']
    metadata_file = OUTPUT_DIR / "metadata.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"\n处理完成！共处理 {len(metadata)} 个 pcap 文件，序列保存在 {OUTPUT_DIR}")
    print(f"元数据文件: {metadata_file}")
    print("\n=== 各类别总序列数统计 ===")
    for idx in range(len(class_names)):
        name = idx_to_name[idx]
        count = class_seq_count[idx]
        print(f"  类别 '{name}' (索引 {idx}): {count} 个序列")
    summary = {
        "total_pcap_files": len(metadata),
        "class_sequence_counts": {
            idx_to_name[idx]: class_seq_count[idx] for idx in range(len(class_names))
        }
    }
    summary_file = OUTPUT_DIR / "class_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n类别统计已保存至: {summary_file}")

if __name__ == "__main__":
    main()