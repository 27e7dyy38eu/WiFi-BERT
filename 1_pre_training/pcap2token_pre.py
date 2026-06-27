import struct
import json
import os
from pathlib import Path

# setting
PCAP_FOLDER = "data/pcap"
DATA_DIR = "data"
OUTPUT_HEADERS_FILE = os.path.join(DATA_DIR, "compact_headers.json")
OUTPUT_SESSIONS_FILE = os.path.join(DATA_DIR, "sessions.json")
OUTPUT_TOKENS_FILE = os.path.join(DATA_DIR, "tokens.json")
OUTPUT_VOCAB_FILE = os.path.join(DATA_DIR, "vocab.json")

MAX_SEQ_LEN = 256
MAC_ADDR_LEN = 6

# 802.11 frame types
TYPE_DATA = 2
SUBTYPE_QOS_DATA = 8
SUBTYPE_DATA = 0

# bucketing
LENGTH_BUCKETS = [
    0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
    1000, 1200, 1500, 2000, 3000
]
IAT_BUCKETS = [
    0,
    100, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000,
    500000, 1000000, 2000000, 5000000, 10000000
]

# special token
PAD_ID = 65536   # [PAD]
UNK_ID = 65537   # [UNK]
CLS_ID = 65538   # [CLS]
SEP_ID = 65539   # [SEP]


def ensure_data_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"创建目录: {DATA_DIR}")

def read_pcap_file(filename):
    with open(filename, 'rb') as f:
        magic_bytes = f.read(4)
        if len(magic_bytes) < 4:
            raise ValueError("PCAP 文件过短")
        magic = struct.unpack('<I', magic_bytes)[0]
        packets = []

        if magic == 0xa1b2c3d4 or magic == 0xd4c3b2a1:  # Standard pcap
            _ = f.read(20)  # skip global header
            _byte_order = '<' if magic == 0xa1b2c3d4 else '>'
            while True:
                pkt_header = f.read(16)
                if not pkt_header or len(pkt_header) < 16:
                    break
                ts_sec, ts_usec, incl_len, orig_len = struct.unpack(_byte_order + 'IIII', pkt_header)
                packet_data = f.read(incl_len)
                packets.append({
                    'data': packet_data,
                    'ts_sec': ts_sec,
                    'ts_usec': ts_usec,
                    'incl_len': incl_len
                })
        else:
            print(f"跳过不支持的格式文件: {filename}")
            return []

        return packets

def parse_radiotap_header(data):
    if len(data) < 4:
        raise ValueError("Radiotap 头过短")
    radiotap_len = struct.unpack('<H', data[2:4])[0]
    return (radiotap_len + 3) & ~3

def is_80211_data_frame(fc1, fc2):
    frame_type = (fc1 >> 2) & 0x03
    subtype = (fc1 >> 4) & 0x0F
    if frame_type != TYPE_DATA:
        return False
    return subtype in (SUBTYPE_DATA, SUBTYPE_QOS_DATA)

def extract_compact_header_from_80211(raw_header, to_ds, from_ds, qos_control_present):
    parts = []
    # Frame Control (2B)
    parts.append(raw_header[0:2])
    # Duration (2B)
    parts.append(raw_header[2:4])

    offset = 4

    offset += MAC_ADDR_LEN * 2  # Addr1, Addr2
    if not (from_ds and to_ds):
        offset += MAC_ADDR_LEN  # Addr3
    if from_ds and to_ds:
        offset += MAC_ADDR_LEN  # Addr4

    # Sequence Control (2B)
    seq_offset = offset
    if seq_offset + 2 > len(raw_header):
        return b''
    parts.append(raw_header[seq_offset:seq_offset+2])

    # QoS Control (2B, if present)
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

def extract_compact_80211_headers(pcap_file):
    try:
        packets = read_pcap_file(pcap_file)
    except FileNotFoundError:
        raise FileNotFoundError(f"找不到文件: {pcap_file}")
    except Exception as e:
        print(f"解析失败 {pcap_file}: {e}")
        return []

    headers_hex = []
    data_frame_count = 0
    failed_count = 0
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

            data_frame_count += 1

            to_ds = bool(fc1 & 0x01)
            from_ds = bool((fc1 >> 1) & 0x01)
            qos_control_present = bool(fc1 & 0x80)

            header_len = 24
            if from_ds and to_ds:
                header_len += MAC_ADDR_LEN
            if qos_control_present:
                header_len += 2

            if len(ieee80211_frame) < header_len:
                failed_count += 1
                continue

            raw_header = ieee80211_frame[:header_len]
            compact_header = extract_compact_header_from_80211(
                raw_header, to_ds, from_ds, qos_control_present
            )
            if not compact_header:
                failed_count += 1
                continue

            len_byte = value_to_byte_bucket(pkt_len, LENGTH_BUCKETS)
            iat_usec = ts_usec_total - last_ts if last_ts > 0 else 0
            iat_byte = value_to_byte_bucket(iat_usec, IAT_BUCKETS)
            metadata_bytes = bytes([len_byte, iat_byte])
            final_header = compact_header + metadata_bytes

            headers_hex.append(final_header.hex())
            last_ts = ts_usec_total

        except Exception as e:
            failed_count += 1
            continue

    file_name = Path(pcap_file).name
    print(f"{file_name} / {data_frame_count} / {len(headers_hex)}")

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
    """将帧头按 '8841 + 紧邻 8842' 模式划分为 session"""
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
            session = to_ds_batch + from_ds_batch
            sessions.append(session)

        while i < n and get_ds_type(hex_headers[i]) == 'other':
            i += 1

    return sessions

# ========== 修改：按 2 字节拆分 ==========
def split_hex_to_2byte(hex_str):
    """
    将 hex 字符串按每 4 个字符（2 字节）拆分。
    如果长度不是 4 的倍数，丢弃末尾不足 4 个字符的部分（并打印警告）。
    """
    tokens = []
    length = len(hex_str)
    for i in range(0, length - (length % 4), 4):
        tokens.append(hex_str[i:i+4])
    if length % 4 != 0:
        print(f"警告: hex 字符串长度 {length} 不是 4 的倍数，丢弃最后 {length % 4} 个字符: {hex_str[-(length % 4):]}")
    return tokens

def flatten_session(session_hex_list):
    """
    将一个 session 的 hex 列表 → 拆分为 2 字节字段的扁平列表。
    每个字段是一个 4 字符的 hex 字符串。
    """
    flat = []
    for hex_str in session_hex_list:
        if len(hex_str) % 2 != 0:   # 基础检查：hex 字符串长度应为偶数（单字节对齐）
            print(f"跳过无效长度帧: {len(hex_str)} 字符 -> {hex_str}")
            continue
        flat.extend(split_hex_to_2byte(hex_str))
    return flat

def hex_to_uint16(hex_str):
    """将 4 字符 hex 转为 0~65535 的整数"""
    try:
        if len(hex_str) == 4:
            value = int(hex_str, 16)
            if 0 <= value <= 65535:
                return value
            else:
                print(f"数值越界: {hex_str} -> {value}")
                return UNK_ID
        else:
            # 长度不是 4，可能是残留的单字节，映射为 UNK
            print(f"无效的 2 字节字段长度: {len(hex_str)} -> {hex_str}")
            return UNK_ID
    except Exception:
        return UNK_ID

def convert_sessions_to_greedy_chunks(sessions_hex):
    """
    贪婪拼接策略，支持会话跨序列分割：
    - 每个序列格式：[CLS] + tokens1 + [SEP] + tokens2 + [SEP] + ... + [PAD]
    - 如果当前序列剩余容量不足以容纳一个会话（包括结尾的[SEP]），
      则从该会话中切出能容纳的部分放入当前序列，
      剩余部分作为一个新的独立会话继续处理（从下一个序列开始）。
    """
    all_chunks = []
    current_chunk = [CLS_ID]
    current_length = 1  # 已包含 [CLS]

    # 用于处理可能被分割的会话的剩余部分
    pending_tokens = []  # 存储尚未处理的 token 列表（来自上一个会话的剩余部分）

    # 将所有 session 的 token 展平为一个生成器，同时支持插入 pending_tokens
    def token_generator():
        for session in sessions_hex:
            # 将当前会话的 hex 字段转换为 token 列表（每个字段是 4 字符的 hex）
            tokens = []
            for field in session:
                if isinstance(field, str):
                    if len(field) == 4:
                        num = hex_to_uint16(field)
                    else:
                        # 如果长度不是 4，尝试转为 UNK
                        num = UNK_ID
                else:
                    num = UNK_ID
                tokens.append(num)
            yield tokens
        # 最后没有更多会话

    # 使用迭代器遍历会话
    session_iter = token_generator()

    # 辅助函数：尝试将 tokens 放入当前 chunk
    def try_append_tokens(tokens):
        nonlocal current_chunk, current_length
        if not tokens:
            return True  # 空列表，视为成功
        needed = len(tokens) + 1  # 需要预留一个 [SEP]
        if current_length + needed <= MAX_SEQ_LEN:
            # 可以完整放入
            current_chunk.extend(tokens)
            current_chunk.append(SEP_ID)
            current_length += needed
            return True
        else:
            # 不能完整放入，尽可能放入一部分
            remaining_capacity = MAX_SEQ_LEN - current_length
            # 至少需要放一个 token + [SEP]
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

    # 主循环
    for tokens in session_iter:
        # 如果存在 pending_tokens，先处理 pending
        while pending_tokens:
            result = try_append_tokens(pending_tokens)
            if result is True:
                pending_tokens = []
                break
            elif isinstance(result, list):
                pending_tokens = result
                # 结束当前序列
                while len(current_chunk) < MAX_SEQ_LEN:
                    current_chunk.append(PAD_ID)
                all_chunks.append(current_chunk)
                # 开始新序列
                current_chunk = [CLS_ID]
                current_length = 1
                continue
            else:  # False
                # 结束当前序列并重试
                while len(current_chunk) < MAX_SEQ_LEN:
                    current_chunk.append(PAD_ID)
                all_chunks.append(current_chunk)
                current_chunk = [CLS_ID]
                current_length = 1
                continue

        # 处理当前会话的 tokens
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
        else:  # False
            # 当前序列已满，结束并重试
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

    # 处理最后的 pending_tokens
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

    # 处理最后一个 chunk
    if len(current_chunk) > 1:
        while len(current_chunk) < MAX_SEQ_LEN:
            current_chunk.append(PAD_ID)
        all_chunks.append(current_chunk)

    print(f"共 {len(sessions_hex)} 个 session，生成 {len(all_chunks)} 个 token chunk")
    return all_chunks

def save_vocab():
    """保存词汇表映射（特殊 token 的 ID）"""
    vocab = {
        "[PAD]": PAD_ID,
        "[UNK]": UNK_ID,
        "[CLS]": CLS_ID,
        "[SEP]": SEP_ID
    }
    with open(OUTPUT_VOCAB_FILE, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, indent=2)
    print(f"Vocab 映射已保存至: {OUTPUT_VOCAB_FILE}")

def main():
    print("开始执行端到端 PCAP 预处理流程（2字节 token）...")

    folder = Path(PCAP_FOLDER)

    if not folder.exists():
        print(f"错误: 指定的 PCAP 目录不存在: {folder}")
        return

    if not folder.is_dir():
        print(f"错误: 指定路径不是一个目录: {folder}")
        return

    pcap_files = list(folder.glob("*.pcap"))
    pcap_files.sort()

    if not pcap_files:
        print(f"在目录中未找到任何 .pcap 文件: {folder}")
        return

    print(f"发现 {len(pcap_files)} 个 PCAP 文件，开始处理...\n")
    ensure_data_dir()

    # 1. 提取所有紧凑帧头
    all_headers_hex = []
    for pcap_file in pcap_files:
        headers = extract_compact_80211_headers(str(pcap_file))
        all_headers_hex.extend(headers)

    if not all_headers_hex:
        print("未提取到任何 802.11 数据帧。")
        return

    total_frames = len(all_headers_hex)

    # 2. 保存原始帧头
    with open(OUTPUT_HEADERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_headers_hex, f, indent=1)
    print(f"所有紧凑帧头已保存至: {OUTPUT_HEADERS_FILE}")

    # 3. 划分会话
    sessions_hex = group_sessions(all_headers_hex)
    print(f"共识别出 {len(sessions_hex)} 个通信会话")

    # 4. 拆分为 2 字节字段
    sessions_flattened = [flatten_session(sess) for sess in sessions_hex]

    # 5. 保存扁平化 session（每个元素是 4 字符的 hex 字符串）
    with open(OUTPUT_SESSIONS_FILE, 'w', encoding='utf-8') as f:
        json.dump(sessions_flattened, f, indent=1)
    print(f"通信会话（2字节字段）已保存至: {OUTPUT_SESSIONS_FILE}")

    # 6. 转换为 BERT token ID 序列
    tokenized_chunks = convert_sessions_to_greedy_chunks(sessions_flattened)

    total_inputs = len(tokenized_chunks)

    # 7. 保存 token 序列
    with open(OUTPUT_TOKENS_FILE, 'w', encoding='utf-8') as f:
        json.dump(tokenized_chunks, f, indent=1)
    print(f"BERT token ID 序列已保存至: {OUTPUT_TOKENS_FILE}")

    # 8. 保存 vocab
    save_vocab()

    # 9. 输出总计信息
    print(f"\n一共得到了 {total_frames} 帧, {total_inputs} 个输入")

    # 10. 示例输出
    print("\n示例输出（第一个 chunk 前 30 个 token）:")
    first_chunk = tokenized_chunks[0][:30]
    print(first_chunk)
    print("解释:")
    print(f"  {CLS_ID} = [CLS]")
    print(f"  x (0~65535) = 2字节字段值（4 hex 字符）")
    print(f"  {SEP_ID} = [SEP]")
    print(f"  {PAD_ID} = [PAD]")

    print("\n端到端预处理完成！")

if __name__ == "__main__":
    main()



#一共得到了 9093455 帧, 139446 个输入