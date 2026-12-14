# Encoder-Decoder NER Audit & Cross-Attention Interpretability (PoC)
### エンコーダ・デコーダ型固有表現抽出（NER）監査およびクロスアテンション解釈性ベンチマーク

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
- `ner_4_metrics_benchmark.png` (Bar chart comparing Span Precision, Span Recall, Span F1-Score, and Token Accuracy)
- `cross_attention_audit.png` (Dual-panel figure displaying the Cross-Attention Entity Focus distribution and the Encoder-Decoder Cross-Attention matrix heatmap)

---

## Setup and Execution / 実行手順

### Local Python Environment / ローカルPython環境
1. Ensure Python 3.12+ is installed in your workspace environment and install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Execute the centralized audit and evaluation pipeline:
   ```bash
   python main.py
   ```
3. Run the automated unit test suite (utilizing lightweight mocked `T5Config` architectures for fast offline execution):
   ```bash
   python -m unittest discover -s tests -p "test_*.py" -v
   ```

---

## Future Roadmap / 今後のロードマップ

To bridge the gap between clean academic benchmarks and enterprise-grade NLP systems, the following architectural upgrades are planned:

- **Full-Scale Dataset & Batched Benchmarking:** Expand beyond the initial validation subset (`n_samples = 25`) to full dataset splits and multi-domain corpora (e.g., OntoNotes 5.0, Few-NERD) using batched tensor inference for statistically robust evaluation.
- **Unstructured & Noisy Text Ingestion Engine:** Move beyond pre-tokenized, pre-ordered Hugging Face arrays by building a preprocessing layer with text normalization, sentence segmentation, and overlapping sliding-window chunking to extract entities from raw, noisy, unformatted documents (PDFs, logs, scraped streams) without exceeding token limits (`max_source_len`).
- **Cloud-Native Encoder Virtualization & Microservice Deployment:** Decouple the encoder-decoder engine into a containerized, cloud-virtualized API service enabling scalable remote GPU/CPU inference.
- **Containerized Isolation & CI/CD Automation:** Package the runtime inside a reproducible container environment and configure automated test pipelines for continuous validation.
- **Parameter-Efficient Fine-Tuning (LoRA / QLoRA):** Benchmark zero-shot `flan-t5-base` extraction against fine-tuned checkpoints on specialized domain corpora.
- **Constrained Decoding & Layer-Wise Attention Attribution:** Implement grammar-guided beam search alongside multi-head attention tracking across all decoder layers.





