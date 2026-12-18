import os

# Suppress tokenizer fork warnings and Hugging Face HTTP/progress logs before model imports
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import numpy as np

from src.config_loader import load_config
from src.data_loader import load_and_format_ner_samples
from src.evaluation import evaluate_and_plot
from src.model_audit import load_seq2seq_engine, run_encoder_decoder_audit


def main() -> None:
    """Executes the 3-stage seq2seq NER evaluation and cross-attention audit pipeline."""
    config = load_config()
    print("Stage 1: Loading annotated NER data...")
    samples = load_and_format_ner_samples(config)

    print(f"Stage 2: Running {config['checkpoint']} audit...")
    tokenizer, model = load_seq2seq_engine(config)
    audit = run_encoder_decoder_audit(samples, tokenizer, model, config)

    print("Stage 3: Evaluating 4 NER metrics & saving plots...")
    metrics = evaluate_and_plot(audit, samples, config)
    for k, v in metrics.items():
        print(f"{k:<18}: {v:.4f}")
    print(f"{'Mean Attn Focus':<18}: {np.mean(audit['attention_scores']):.4f}")


if __name__ == "__main__":
    main()



