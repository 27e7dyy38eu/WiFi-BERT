# WiFi-BERT Training Code and Token Dataset

## Overview

This repository provides pre-processed **training code for WiFi-BERT and an 802.11 data frame token dataset**, including pre-training, fine-tuning, and baseline model comparisons, suitable for machine learning/deep learning tasks in wireless network traffic analysis, intrusion detection, protocol reverse engineering, and more.

Due to the strict storage size limits per repository and individual file on GitHub, the original complete **802.11 data frame pcap files** cannot be hosted directly here. Therefore, this repository only provides the cleaned, segmented, and vectorized **Token sequence dataset** (lightweight text/numeric format) for quick download and use.

## Dataset Description

- **Processed Token Dataset**:  
  - Format: `JSON`  
  - Content: Each line represents a data frame's key fields (e.g., frame header, control fields, addresses, sequence numbers, etc.) encoded as discrete token sequences, with labels (e.g., frame type, subtype, encryption status, etc.) preserved.  
  - Size: ~ `1 GB`

- **Original pcap files**:  
  - Contain full raw binary data of 802.11 wireless frames, suitable for deep protocol parsing, custom feature extraction, or experiment replication.  
  - Due to large size (~`12 GB`), they have been uploaded to **Baidu Netdisk**.

## Download Original pcap Files

The original 802.11 data frame pcap files can be downloaded from Baidu Netdisk:

**Link**: [https://pan.baidu.com/s/1EFVpm27YMZ92SEXE0H5xFA ]  
**Extraction Code**: [WIFI]

## Usage Recommendations

1. If you only need to train/validate models, you can directly use the Token dataset in this repository.
2. If you need to re-extract features, verify preprocessing logic, or perform low‑level protocol analysis, please download the original pcap files and use the preprocessing scripts provided in this repository to convert them yourself.

## File Structure

```
.
├── README.md
├── 1_pre-training/           # Pre-training
│   ├── data/                 # Pre-training token data
│   ├── model/                # Pre-trained model storage
│   ├── pcap2token_pre.py     # Pre-training data processing code (pcap to token)
│   ├── bert.py               # Pre-training BERT model code
│   ├── test_pre.py           # Pre-training test code
│   └── run.ipynb             # Jupyter notebook
├── 2_fine-tuning/
│   ├── processed_sequences/  # Fine-tuning token data
│   ├── model/                # Pre-trained model storage
│   ├── finetuned_model/      # Fine-tuned model storage
│   ├── pcap2token_ft.py
│   ├── ft.py                 # Fine-tuning model code
│   ├── test_ft.py
│   └── run.ipynb
└── LICENSE
    ├── model/                # Pre-trained model storage
    ├── newmodel/             # Full model storage
    ├── rf.py                 # Baseline: Random Forest
    ├── LSTM.py               # Baseline: LSTM
    ├── ft.py                 # Fine-tuning model code
    ├── new.py
    ├── final.py
    └── run.ipynb
```

## Citation and License

If you use this dataset in your research, please cite this repository.  
This dataset is distributed under the [MIT / CC BY-NC 4.0] license.

## Contact

For any questions or requests, please contact us via email: `hanz78843@gmail.com`
If you enjoy this project, please star it.
**Last Updated**: 2026-07-01

