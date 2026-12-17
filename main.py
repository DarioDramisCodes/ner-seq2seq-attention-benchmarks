# type: ignore

import os
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, logging as hf_logging

hf_logging.set_verbosity_error()
matplotlib.use("Agg")

BASE_DIR = Path(__file__).resolve().parent

CONFIG = {
    "seed": 26,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "checkpoint": "google/flan-t5-base",
    "max_source_len": 128,
    "max_target_len": 64,
    "dataset_name": "lhoestq/conll2003",
    "split": "validation",
    "n_samples": 25,
    "attention_layer_idx": -1,
    "label_map": {
        0: "O", 1: "B-PER", 2: "I-PER", 3: "B-ORG",
        4: "I-ORG", 5: "B-LOC", 6: "I-LOC", 7: "B-MISC", 8: "I-MISC"
    },
}

np.random.seed(CONFIG["seed"])
torch.manual_seed(CONFIG["seed"])


def extract_spans_from_bio(tokens: list[str], bio_tags: list[str]) -> list[dict]:
    """Converts token-level BIO tags into structured entity span dictionaries."""
    spans, curr_toks, curr_type = [], [], None
    for tok, tag in zip(tokens, bio_tags):
        if tag.startswith("B-"):
            if curr_toks:
                spans.append({"text": " ".join(curr_toks), "type": curr_type})
            curr_toks, curr_type = [tok], tag[2:]
        elif tag.startswith("I-") and curr_type == tag[2:]:
            curr_toks.append(tok)
        else:
            if curr_toks:
                spans.append({"text": " ".join(curr_toks), "type": curr_type})
            curr_toks, curr_type = [], None
    if curr_toks:
        spans.append({"text": " ".join(curr_toks), "type": curr_type})
    return spans


def load_and_format_ner_samples() -> list[dict]:
    """Loads annotated NER records and builds seq2seq prompt/target pairs."""
    raw_ds = load_dataset(
        CONFIG["dataset_name"], split=CONFIG["split"]
    ).select(range(CONFIG["n_samples"]))
    samples = []
    for row in raw_ds:
        tokens = row["tokens"]
        bio_tags = [CONFIG["label_map"][t] for t in row["ner_tags"]]
        entities = extract_spans_from_bio(tokens, bio_tags)
        target_str = "; ".join([f"{e['text']} [{e['type']}]" for e in entities]) or "NONE"
        prompt = f"Extract named entities (PER, ORG, LOC, MISC) from text: {' '.join(tokens)}"
        samples.append({
            "tokens": tokens, "bio_tags": bio_tags, "entities": entities,
            "prompt": prompt, "target_str": target_str,
        })
    return samples


def load_seq2seq_engine() -> tuple:
    """Loads local Hugging Face encoder-decoder model with hidden state & attention hooks."""
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["checkpoint"])
    model = AutoModelForSeq2SeqLM.from_pretrained(
        CONFIG["checkpoint"], output_attentions=True, output_hidden_states=True
    ).to(CONFIG["device"])
    model.eval()
    return tokenizer, model


def compute_cross_attention_reliability(
    cross_attn: np.ndarray, entities: list[dict], tokenizer, input_ids: list[int]
) -> float:
    """Audits fraction of decoder cross-attention mass focused on ground-truth entity subwords."""
    if not entities:
        return 1.0
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    ent_subwords = {sw for ent in entities for sw in tokenizer.tokenize(ent["text"])}
    mask = np.array([1.0 if tok in ent_subwords else 0.0 for tok in tokens])
    if mask.sum() == 0:
        return 0.0
    return float(np.clip((cross_attn * mask[None, :]).sum(axis=-1).mean(), 0.0, 1.0))


def align_predictions_to_bio(tokens: list[str], pred_text: str) -> list[str]:
    """Aligns generated 'Entity [TYPE]' spans back to token-level BIO tags."""
    bio = ["O"] * len(tokens)
    matches = re.findall(r"([^;\[\]]+?)\s*\[(PER|ORG|LOC|MISC)\]", pred_text)
    sent_lower = [t.lower() for t in tokens]
    for ent_text, ent_type in matches:
        ent_toks = ent_text.strip().lower().split()
        n = len(ent_toks)
        for idx in range(len(sent_lower) - n + 1):
            if sent_lower[idx : idx + n] == ent_toks:
                bio[idx] = f"B-{ent_type}"
                for offset in range(1, n):
                    bio[idx + offset] = f"I-{ent_type}"
    return bio


def run_encoder_decoder_audit(samples: list[dict], tokenizer, model) -> dict:
    """Runs forward & autoregressive passes, extracting internal states and cross-attention."""
    device, layer_idx = CONFIG["device"], CONFIG["attention_layer_idx"]
    y_true, y_pred, attn_scores, heatmap_data = [], [], [], None
    with torch.no_grad():
        for i, s in enumerate(samples):
            enc = tokenizer(s["prompt"], return_tensors="pt", truncation=True, max_length=CONFIG["max_source_len"]).to(device)
            dec = tokenizer(s["target_str"], return_tensors="pt", truncation=True, max_length=CONFIG["max_target_len"]).to(device)
            out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, labels=dec.input_ids)
            cross_attn = out.cross_attentions[layer_idx][0].mean(dim=0).cpu().numpy()
            attn_scores.append(compute_cross_attention_reliability(cross_attn, s["entities"], tokenizer, enc.input_ids[0].tolist()))
            gen_ids = model.generate(input_ids=enc.input_ids, max_new_tokens=CONFIG["max_target_len"])
            y_true.append(s["bio_tags"])
            y_pred.append(align_predictions_to_bio(s["tokens"], tokenizer.decode(gen_ids[0], skip_special_tokens=True)))
            if i == 0:
                heatmap_data = (cross_attn, tokenizer.convert_ids_to_tokens(enc.input_ids[0]), tokenizer.convert_ids_to_tokens(dec.input_ids[0]))
    return {"y_true": y_true, "y_pred": y_pred, "attention_scores": attn_scores, "heatmap_data": heatmap_data}


def evaluate_and_plot(audit: dict, samples: list[dict], output_dir: Path = BASE_DIR) -> dict:
    """Computes strict span Precision, Recall, F1 + Token Accuracy and saves diagnostic plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tp = fp = fn = 0
    for s, pred_bio in zip(samples, audit["y_pred"]):
        true_set = {(e["text"].lower(), e["type"]) for e in s["entities"]}
        pred_set = {(e["text"].lower(), e["type"]) for e in extract_spans_from_bio(s["tokens"], pred_bio)}
        tp += len(true_set & pred_set)
        fp += len(pred_set - true_set)
        fn += len(true_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    flat_true = [t for seq in audit["y_true"] for t in seq]
    flat_pred = [t for seq in audit["y_pred"] for t in seq]
    tok_acc = sum(t == p for t, p in zip(flat_true, flat_pred)) / len(flat_true) if flat_true else 0.0
    metrics = {"Span Precision": precision, "Span Recall": recall, "Span F1-Score": f1, "Token Accuracy": tok_acc}

    plt.figure(figsize=(7, 4))
    sns.barplot(x=list(metrics.keys()), y=list(metrics.values()), hue=list(metrics.keys()), palette="viridis", legend=False)
    plt.title(f"Encoder-Decoder NER Evaluation ({CONFIG['checkpoint']})")
    plt.ylim(0, 1.08)
    for i, val in enumerate(metrics.values()):
        plt.text(i, val + 0.02, f"{val:.2%}", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "ner_4_metrics_benchmark.png", dpi=300)
    plt.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(audit["attention_scores"], bins=10, kde=True, ax=ax1, color="teal")
    ax1.set_title("Cross-Attention Entity Focus Distribution")
    if audit["heatmap_data"] is not None:
        mat, src, tgt = audit["heatmap_data"]
        sns.heatmap(mat[:12, :20], xticklabels=src[:20], yticklabels=tgt[:12], cmap="magma", ax=ax2)
        ax2.set_title("Encoder-Decoder Cross-Attention Matrix")
        ax2.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "cross_attention_audit.png", dpi=300)
    plt.close()
    return metrics


def main():
    print("Stage 1: Loading annotated NER data...")
    samples = load_and_format_ner_samples()
    print(f"Stage 2: Running {CONFIG['checkpoint']} audit...")
    tokenizer, model = load_seq2seq_engine()
    audit = run_encoder_decoder_audit(samples, tokenizer, model)
    print("Stage 3: Evaluating 4 NER metrics & saving plots...")
    metrics = evaluate_and_plot(audit, samples)
    for k, v in metrics.items():
        print(f"{k:<18}: {v:.4f}")
    print(f"{'Mean Attn Focus':<18}: {np.mean(audit['attention_scores']):.4f}")


if __name__ == "__main__":
    main()


