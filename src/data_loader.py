from datasets import load_dataset


def extract_spans_from_bio(tokens: list[str], bio_tags: list[str]) -> list[dict]:
    """Converts token-level BIO sequences into structured entity span dicts."""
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


def load_and_format_ner_samples(config: dict) -> list[dict]:
    """Loads annotated NER records and builds seq2seq prompt/target pairs."""
    raw_ds = load_dataset(
        config["dataset_name"], split=config["split"]
    ).select(range(config["n_samples"]))
    samples = []
    for row in raw_ds:
        tokens = row["tokens"]
        bio_tags = [config["label_map"][t] for t in row["ner_tags"]]
        entities = extract_spans_from_bio(tokens, bio_tags)
        target_str = "; ".join([f"{e['text']} [{e['type']}]" for e in entities]) or "NONE"
        prompt = f"Extract named entities (PER, ORG, LOC, MISC) from text: {' '.join(tokens)}"
        samples.append({
            "tokens": tokens,
            "bio_tags": bio_tags,
            "entities": entities,
            "prompt": prompt,
            "target_str": target_str,
        })
    return samples
