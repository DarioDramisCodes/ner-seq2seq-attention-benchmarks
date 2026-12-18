# Encoder-Decoder NER Audit & Cross-Attention Interpretability (PoC)
### エンコーダ・デコーダ型固有表現抽出（NER）監査およびクロスアテンション解釈性ベンチマーク

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Seq2Seq-EE4C2C)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Flan--T5-FFD21E)
![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub_Actions-2088FF)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)

## Project Overview / プロジェクト概要

This Proof of Concept (PoC) demonstrates an end-to-end Sequence-to-Sequence (Seq2Seq) Named Entity Recognition (NER) evaluation and interpretability pipeline. Rather than relying on traditional token-level classification heads, this architecture reformulates entity extraction (`PER`, `ORG`, `LOC`, `MISC`) as a generative text-to-text task utilizing `google/flan-t5-base` evaluated on the CoNLL-2003 benchmark (`lhoestq/conll2003`, validation split).

While standard Hugging Face benchmarks provide pre-segmented, pre-tokenized, and relatively clean sentence arrays, this PoC establishes the foundational auditing mechanics required before scaling to noisy, unformatted production text. Beyond standard span-level and token-level performance metrics, the runtime hooks directly into the Transformer's internal decoder states to audit **Cross-Attention Entity Focus**, measuring how reliably decoder attention heads ground generated entity spans onto ground-truth source subwords.

---

## Pipeline Stages / パイプラインの各ステージ

### 1. Data Ingestion & BIO-to-Span Reformulation / データ読み込みとスパン変換
Loads annotated validation sequences (`n_samples = 25`, deterministic `seed = 26`) from `lhoestq/conll2003` and transforms pre-tokenized BIO tags into structured generative prompt/target pairs:
- Parses `B-*` and `I-*` tag sequences into contiguous entity span dictionaries (`PER`, `ORG`, `LOC`, `MISC`).
- Builds instruction-tuned source prompts (`max_source_len = 128`) paired with structured target strings (`Entity [TYPE]`) or `NONE` fallback states (`max_target_len = 64`).

### 2. Seq2Seq Inference & Cross-Attention Hook / 推論実行とクロスアテンション監査
Initializes the local Hugging Face encoder-decoder engine (`google/flan-t5-base`) in evaluation mode with `output_attentions=True` and `output_hidden_states=True`:
- Executes teacher-forced forward passes to extract head-averaged decoder cross-attention matrices from the final decoder layer (`attention_layer_idx = -1`).
- Computes a custom **Cross-Attention Reliability Score**, quantifying the normalized fraction of decoder attention mass concentrated on ground-truth entity subword tokens.
- Executes autoregressive generation (`model.generate`) and realigns predicted text spans back into token-level BIO sequences via regex-guided matching.

### 3. Multi-Metric Evaluation & Diagnostic Visualization / 評価指標の算出と可視化
Evaluates generative extraction quality across strict entity boundaries and token-level alignments, exporting high-resolution diagnostic plots:
- Computes strict **Span Precision**, **Span Recall**, **Span F1-Score**, and overall **Token Accuracy**.
- Generates a comparative bar chart of the 4 core NER metrics alongside a dual-panel cross-attention focus distribution and token-to-token attention matrix heatmap.

---

## Analytical Artifacts / 生成される成果物
Upon execution, the runtime exports the following diagnostic visual assets directly within the workspace:
- `attention_allocation_breakdown.png` (Comparison of attention mass directed to entity vs. background tokens)
- `class_imbalance_vs_predictions.png` (Distribution of dataset entity frequencies against model predictions)
- `ner_4_metrics_benchmark.png` (Bar chart comparing Span Precision, Span Recall, Span F1-Score, and Token Accuracy)
- `cross_attention_audit.png` (Dual-panel figure displaying the Cross-Attention Entity Focus distribution and the Encoder-Decoder Cross-Attention matrix heatmap)

---

## Setup and Execution / 実行手順

### Method A: Local Python Environment / ローカルPython環境
1. Install the required packages on Python 3.12+:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the evaluation and interpretability pipeline:
   ```bash
   python main.py
   ```
3. Execute the unit test suite:
   ```bash
   python -m unittest discover -s tests -p "test_*.py" -v
   ```

### Method B: Containerized Isolation (Docker) / Docker環境
This pipeline runs as a standalone batch job with pre-cached `google/flan-t5-base` weights:
1. Build the Docker image (runs unit tests automatically during build):
   ```bash
   docker build -t ner-seq2seq-attention-benchmarks .
   ```
2. Execute the container:
   ```bash
   docker run --rm ner-seq2seq-attention-benchmarks
   ```
---

## Future Roadmap / 今後のロードマップ

To bridge the gap between clean academic benchmarks and enterprise-grade NLP systems, the following architectural upgrades are planned:

- **Full-Scale Dataset & Batched Benchmarking:** Expand beyond the initial validation subset (`n_samples = 25`) to full dataset splits and multi-domain corpora (e.g., OntoNotes 5.0, Few-NERD) using batched tensor inference for statistically robust evaluation.
- **Unstructured & Noisy Text Ingestion Engine:** Move beyond pre-tokenized, pre-ordered Hugging Face arrays by building a preprocessing layer with text normalization, sentence segmentation, and overlapping sliding-window chunking to extract entities from raw, noisy, unformatted documents (PDFs, logs, scraped streams) without exceeding token limits (`max_source_len`).
- **Cloud-Native Encoder Virtualization & Microservice Deployment:** Decouple the encoder-decoder engine into a containerized, cloud-virtualized API service enabling scalable remote GPU/CPU inference.
- **Parameter-Efficient Fine-Tuning (LoRA / QLoRA):** Benchmark zero-shot `flan-t5-base` extraction against fine-tuned checkpoints on specialized domain corpora.
- **Constrained Decoding & Layer-Wise Attention Attribution:** Implement grammar-guided beam search alongside multi-head attention tracking across all decoder layers.





