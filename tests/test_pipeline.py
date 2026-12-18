import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import numpy as np
import torch
from transformers import T5Config, T5ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config_loader import load_config
from src.data_loader import extract_spans_from_bio
from src.evaluation import evaluate_and_plot
from src.model_audit import load_seq2seq_engine, run_encoder_decoder_audit


class TestEncoderDecoderNerPipeline(unittest.TestCase):
    """End-to-end unit test suite covering span logic, checkpoint loading, audit, and metrics."""

    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.tiny_config = T5Config(
            vocab_size=32128,
            d_model=32,
            d_kv=8,
            d_ff=64,
            num_layers=1,
            num_decoder_layers=1,
            num_heads=2,
            decoder_start_token_id=0,
            pad_token_id=0,
            eos_token_id=1,
            output_attentions=True,
            attn_implementation="eager",
            output_hidden_states=True,
        )
        cls.tiny_model = T5ForConditionalGeneration(cls.tiny_config)

    def setUp(self):
        np.random.seed(self.config["seed"])
        torch.manual_seed(self.config["seed"])

    def test_stage1_bio_span_extraction(self):
        tokens = ["Alice", "works", "at", "CERN", "in", "Geneva"]
        tags = ["B-PER", "O", "O", "B-ORG", "O", "B-LOC"]
        spans = extract_spans_from_bio(tokens, tags)
        self.assertEqual(
            spans,
            [
                {"text": "Alice", "type": "PER"},
                {"text": "CERN", "type": "ORG"},
                {"text": "Geneva", "type": "LOC"},
            ],
        )

    def test_stage2_checkpoint_engine_loading(self):
        with (
            patch("src.model_audit.AutoModelForSeq2SeqLM.from_pretrained", return_value=self.tiny_model),
            patch("src.model_audit.AutoTokenizer.from_pretrained", return_value=MagicMock()),
        ):
            tokenizer, model = load_seq2seq_engine(self.config)
            self.assertIsNotNone(tokenizer)
            self.assertFalse(model.training)
            self.assertTrue(model.config.output_attentions)

    def test_stage3_encoder_decoder_audit_execution(self):
        class StubTokenizer:
            def __call__(self, text, return_tensors="pt", truncation=True, max_length=128):
                ids = torch.tensor([[10, 25, 42, 1]], dtype=torch.long)
                mask = torch.ones_like(ids)
                return type("Batch", (), {"input_ids": ids, "attention_mask": mask, "to": lambda self, dev: self})()

            def convert_ids_to_tokens(self, ids):
                return ["Extract", ":", "▁Alice", "▁CERN", "</s>"][: len(ids)]

            def tokenize(self, text):
                return ["▁Alice"] if "Alice" in text else ["▁CERN"]

            def decode(self, token_ids, skip_special_tokens=True):
                return "Alice [PER]; CERN [ORG]"

        mock_samples = [
            {
                "tokens": ["Alice", "visited", "CERN"],
                "bio_tags": ["B-PER", "O", "B-ORG"],
                "entities": [{"text": "Alice", "type": "PER"}, {"text": "CERN", "type": "ORG"}],
                "prompt": "Extract named entities: Alice visited CERN",
                "target_str": "Alice [PER]; CERN [ORG]",
            }
        ]

        results = run_encoder_decoder_audit(mock_samples, StubTokenizer(), self.tiny_model, self.config)
        self.assertEqual(results["y_pred"][0], ["B-PER", "O", "B-ORG"])
        self.assertTrue(0.0 <= results["attention_scores"][0] <= 1.0)
        self.assertTrue(0.0 <= results["prompt_attention_scores"][0] <= 1.0)

    def test_stage4_evaluate_and_plot_metrics(self):
        mock_samples = [
            {
                "tokens": ["Alice", "visited", "Paris"],
                "bio_tags": ["B-PER", "O", "B-LOC"],
                "entities": [{"text": "Alice", "type": "PER"}, {"text": "Paris", "type": "LOC"}],
            }
        ]
        mock_audit = {
            "y_true": [["B-PER", "O", "B-LOC"]],
            "y_pred": [["B-PER", "O", "B-LOC"]],
            "attention_scores": [0.75],
            "prompt_attention_scores": [0.15],
            "heatmap_data": (np.random.rand(4, 4), ["t1", "t2", "t3", "</s>"], ["o1", "o2", "o3", "</s>"]),
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            metrics = evaluate_and_plot(mock_audit, mock_samples, self.config, output_dir=tmp_path)
            self.assertAlmostEqual(metrics["Span F1-Score"], 1.0, places=5)
            self.assertTrue((tmp_path / "ner_4_metrics_benchmark.png").exists())
            self.assertTrue((tmp_path / "cross_attention_audit.png").exists())
            self.assertTrue((tmp_path / "class_imbalance_vs_predictions.png").exists())
            self.assertTrue((tmp_path / "attention_allocation_breakdown.png").exists())


if __name__ == "__main__":
    unittest.main()



