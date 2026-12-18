import re
import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def load_seq2seq_engine(config: dict) -> tuple:
    """Loads local Hugging Face encoder-decoder model with hidden state & attention hooks."""
    tokenizer = AutoTokenizer.from_pretrained(config["checkpoint"])
    model = AutoModelForSeq2SeqLM.from_pretrained(
        config["checkpoint"], output_attentions=True, output_hidden_states=True
    ).to(config["device"])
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


def compute_prompt_attention_leakage(
    cross_attn: np.ndarray, tokenizer, input_ids: list[int]
) -> float:
    """Measures fraction of decoder cross-attention leaked onto the static instruction prefix."""
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    try:
        colon_idx = tokens.index(":") + 1
    except ValueError:
        return 0.0
    mask = np.array([1.0 if i < colon_idx else 0.0 for i in range(len(tokens))])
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


def run_encoder_decoder_audit(samples: list[dict], tokenizer, model, config: dict) -> dict:
    """Runs forward & autoregressive passes, extracting internal states and cross-attention."""
    device, layer_idx = config["device"], config["attention_layer_idx"]
    y_true, y_pred, attn_scores, prompt_scores, heatmap_data = [], [], [], [], None
    with torch.no_grad():
        for i, s in enumerate(samples):
            enc = tokenizer(
                s["prompt"], return_tensors="pt", truncation=True, max_length=config["max_source_len"]
            ).to(device)
            dec = tokenizer(
                s["target_str"], return_tensors="pt", truncation=True, max_length=config["max_target_len"]
            ).to(device)
            out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, labels=dec.input_ids)
            cross_attn = out.cross_attentions[layer_idx][0].mean(dim=0).cpu().numpy()
            attn_scores.append(
                compute_cross_attention_reliability(cross_attn, s["entities"], tokenizer, enc.input_ids[0].tolist())
            )
            prompt_scores.append(
                compute_prompt_attention_leakage(cross_attn, tokenizer, enc.input_ids[0].tolist())
            )
            gen_ids = model.generate(input_ids=enc.input_ids, max_new_tokens=config["max_target_len"])
            y_true.append(s["bio_tags"])
            y_pred.append(align_predictions_to_bio(s["tokens"], tokenizer.decode(gen_ids[0], skip_special_tokens=True)))
            if i == 0:
                heatmap_data = (
                    cross_attn,
                    tokenizer.convert_ids_to_tokens(enc.input_ids[0]),
                    tokenizer.convert_ids_to_tokens(dec.input_ids[0]),
                )
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "attention_scores": attn_scores,
        "prompt_attention_scores": prompt_scores,
        "heatmap_data": heatmap_data,
    }
