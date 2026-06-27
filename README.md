# WiFi-BERT 📶🧠

> 基于 BERT 预训练范式的加密无线 802.11 数据帧 APP 识别系统

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

---

## 📢 重要：数据可用性声明

> [!CAUTION]
> **由于 GitHub 平台的存储和文件大小限制，本仓库不包含任何原始的无标签/带标签 PCAP 数据集。**
>
> 如需获取实验所用的加密 802.11 流量数据（包括预训练语料和微调标注样本），请通过邮件联系作者，我们将在核实用途后提供下载链接或传输方式。
>
> 📧 **联系邮箱**：`hanz78843@gmail.com` （请替换为你的实际邮箱）

---

## 🎯 项目简介

WiFi-BERT 是一个针对**加密无线网络流量**的深度学习框架。本项目将 NLP 领域的 BERT 预训练思想迁移至无线通信领域：

- **核心思想**：将设备与路由器之间的报文交互视为"对话",将连续的上行帧流和紧随其后的下行帧流视为一次"对话"。
- **技术突破**：在不解密数据负载（Payload）的前提下，仅利用帧头部（Header）和帧长度等元数据特征，通过自监督学习捕捉流量的时序模式。
- **最终目标**：通过预训练（Pre-training）+ 微调（Fine-tuning），精准识别加密数据帧流所属的移动 APP（如微信、抖音、浏览器等）。

---

## 🗂 项目结构

```text
WiFi-BERT/
├── 1_pre_training/               # 阶段一：无监督预训练
│   ├── data/
│   │   └── pcap/                 # 放入无标签的加密pcap文件（建议 > 100万帧）
│   ├── model/                    # 预训练模型导出处
│   ├── pcap2token.py             # 预处理：将pcap转换为BERT可接受的token序列
│   └── bert.py                   # 预训练主脚本（MLM任务）
├── 2_fine_tuning/                # 阶段二：有监督微调
│   ├── data/
│   │   └── pcap/                 # 放入带APP标签的pcap文件
│   ├── model/                    # 存放从阶段一复制过来的预训练权重
│   ├── pcap2token.py             # 预处理：带标签数据的tokenization
│   └── ft.py                     # 微调主脚本（分类任务）
└── 3_test/                       # 阶段三：模型测试与评估            
    └── test.py                   # 加载微调后的模型进行推理
```
---

## ⚙️ 环境依赖与安装

确保你的环境已安装 Python 3.8+ 和 CUDA（如果使用 GPU）。

```bash
# 克隆项目
git clone https://github.com/YOUR_GITHUB_USERNAME/WiFi-BERT.git
cd WiFi-BERT

# 安装依赖（推荐使用虚拟环境）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy pandas scapy tqdm scikit-learn transformers
```

---

## 🚀 快速开始（完整工作流）

请严格按照以下 5 个步骤执行，**文件夹路径请勿随意修改**，以保证代码间的相对引用正确。

### 📌 步骤 1：准备数据集

> [!IMPORTANT]
> **数据获取提示**：本仓库不直接托管 PCAP 文件（因体积过大）。若你手头没有合适的无线抓包数据，请发送邮件至 `YOUR_EMAIL@EXAMPLE.COM` 咨询数据集获取事宜。

- **预训练数据**：将**无标签**的加密 802.11 pcap 文件放入 `1_pre_training/data/pcap/` 目录。
  > ⚠️ **建议**：为保证预训练效果，建议提供 **不少于 100 万帧** 混合流量的 pcap 文件（可混合多个抓包文件）。

- **微调数据**：将**带有 APP 标签**的 pcap 文件夹放入 `2_fine_tuning/data/pcap/` 目录。
  > 📝 **标签要求**：文件夹名为APP名（如 `wechat`, `tiktok`）,文件夹内的pcap文件名无特殊要求，但需保证所有pcap不能同名。

---

### 📌 步骤 2：数据预处理（Pcap → Token）

分别运行两个阶段下的 `pcap2token.py`，将原始二进制帧转换为 PyTorch 可读的张量（Tensor）或 Numpy 数组。

```bash
# 1. 预处理无标签数据（用于预训练）

# 2. 预处理带标签数据（用于微调）
```
> 执行后，你会在各自的 `data` 文件夹下看到`.json` 格式的序列化文件。
---

### 📌 步骤 3：无监督预训练（Pre-training）

运行 MLM（掩码语言模型）预训练脚本。该阶段不依赖标签，通过遮蔽帧序列中的部分 Token 让模型学习 WiFi 流量的上下文特征。

```bash
cd ../1_pre_training
```
- 模型训练完成后，**预训练权重（如 `model.pth`）** 将自动导出到目录下的 `model/` 文件夹。

---

### 📌 步骤 4：有监督微调（Fine-tuning）

将上一步产出的预训练模型迁移至分类任务（即识别 APP）。

```bash
# 1. 将预训练模型复制到微调目录下

# 2. 运行微调脚本

```
- 微调过程会基于你的带标签数据进行参数调整，最终产出的适配器权重保存在 `2_fine_tuning/model`。

---

### 📌 步骤 5：模型测试（Testing）

使用测试集评估微调后模型在真实环境下的泛化能力。

- 脚本将输出这些测试pcap的各类概率。

---


## 🤝 贡献与反馈

非常欢迎提出 Issue 或 Pull Request！

1. 如有疑问，请在 [Issues](../../issues) 中详细描述你的运行环境、错误日志和数据集情况。
2. 如果你想增加新的骨干网络适配 WiFi 流量，请参考 `1_pre_training/bert.py` 的架构进行扩展。

---

## 📄 许可证

本项目采用 [MIT License](./LICENSE) 开源协议，欢迎学术引用和工业落地参考。

---

---

**⭐ 如果这个项目对你有帮助，别忘了点个 Star！**
```
