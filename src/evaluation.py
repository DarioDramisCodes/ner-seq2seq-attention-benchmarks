from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import extract_spans_from_bio
from src.paths import get_plot_path

matplotlib.use("Agg")


def evaluate_and_plot(
    audit: dict, samples: list[dict], config: dict, output_dir: Path | None = None
) -> dict:
    """Computes strict span Precision, Recall, F1 + Token Accuracy and saves 4 diagnostic plots."""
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

    # --- PNG 1: 4 NER Metrics Benchmark ---
    plt.figure(figsize=(7, 4))
    sns.barplot(x=list(metrics.keys()), y=list(metrics.values()), hue=list(metrics.keys()), palette="viridis", legend=False)
    plt.title(f"Encoder-Decoder NER Evaluation ({config['checkpoint']})")
    plt.ylim(0, 1.08)
    for i, val in enumerate(metrics.values()):
        plt.text(i, val + 0.02, f"{val:.2%}", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(get_plot_path("ner_4_metrics_benchmark.png", output_dir), dpi=300)
    plt.close()

    # --- PNG 2: Cross-Attention Entity Focus & Matrix ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(audit["attention_scores"], bins=10, kde=True, ax=ax1, color="teal")
    ax1.set_title("Cross-Attention Entity Focus Distribution")
    if audit["heatmap_data"] is not None:
        mat, src, tgt = audit["heatmap_data"]
        sns.heatmap(mat[:12, :20], xticklabels=src[:20], yticklabels=tgt[:12], cmap="magma", ax=ax2)
        ax2.set_title("Encoder-Decoder Cross-Attention Matrix")
        ax2.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(get_plot_path("cross_attention_audit.png", output_dir), dpi=300)
    plt.close()

    # --- PNG 3: Ground-Truth vs Predicted Class Distribution (Imbalance Trap) ---
    categories = ["O", "PER", "ORG", "LOC", "MISC"]
    norm_true = [t.split("-")[-1] for t in flat_true]
    norm_pred = [p.split("-")[-1] for p in flat_pred]
    true_counts = [norm_true.count(c) for c in categories]
    pred_counts = [norm_pred.count(c) for c in categories]

    x = range(len(categories))
    width = 0.36
    plt.figure(figsize=(8, 4.5))
    plt.bar([i - width / 2 for i in x], true_counts, width=width, label="Ground Truth", color="#2b5c8f")
    plt.bar([i + width / 2 for i in x], pred_counts, width=width, label="Zero-Shot Predicted", color="#e07a5f")
    plt.xticks(list(x), categories)
    plt.ylabel("Token Count")
    plt.title("Class Imbalance Trap: Ground-Truth vs. Zero-Shot Predictions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(get_plot_path("class_imbalance_vs_predictions.png", output_dir), dpi=300)
    plt.close()

    # --- PNG 4: Cross-Attention Allocation Breakdown (Instruction vs Context vs Entities) ---
    ent_mean = float(sum(audit["attention_scores"]) / len(audit["attention_scores"])) if audit["attention_scores"] else 0.0
    prompt_list = audit.get("prompt_attention_scores", [0.0] * len(audit["attention_scores"]))
    prompt_mean = float(sum(prompt_list) / len(prompt_list)) if prompt_list else 0.0
    context_mean = max(0.0, 1.0 - ent_mean - prompt_mean)

    alloc_labels = ["Instruction Prefix\n(Prompt Leakage)", "Non-Entity Text\n(Context Noise)", "Ground-Truth\nEntities"]
    alloc_vals = [prompt_mean, context_mean, ent_mean]
    plt.figure(figsize=(7.5, 4.5))
    sns.barplot(x=alloc_labels, y=alloc_vals, hue=alloc_labels, palette=["#d95f02", "#7570b3", "#1b9e77"], legend=False)
    plt.ylim(0, 1.05)
    plt.ylabel("Mean Attention Mass Share")
    plt.title("Where Does Decoder Cross-Attention Go? (Mean Mass Allocation)")
    for i, val in enumerate(alloc_vals):
        plt.text(i, val + 0.02, f"{val:.1%}", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(get_plot_path("attention_allocation_breakdown.png", output_dir), dpi=300)
    plt.close()

    return metrics
