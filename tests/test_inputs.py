"""Input checks that do not require a model download."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from evicon.reader import VisRAGRetriever
from scripts.evaluate_evicon import evaluation_split, validate_folds


class InputTest(unittest.TestCase):
    def test_missing_split_and_fold_do_not_fall_back(self):
        records = [{"domain": "InfoVQA", "split": "train"}, {"domain": "SlideVQA", "split": "val"}]
        with self.assertRaisesRegex(ValueError, "No records"):
            evaluation_split(records, "test")
        with self.assertRaisesRegex(ValueError, "SlideVQA"):
            validate_folds(records, {"InfoVQA": {}})
        self.assertEqual(evaluation_split(records, "val"), records[1:])
        self.assertEqual(evaluation_split([{"qid": "x"}], "test"), [{"qid": "x"}])
        self.assertEqual(evaluation_split(records + [{"qid": "x"}], "train"), records[:1])

    def test_visrag_encoder_uses_model_mask_and_positional_weights(self):
        retriever = VisRAGRetriever.__new__(VisRAGRetriever)
        retriever.tokenizer = object()

        def forward(*, text, image, tokenizer):
            self.assertIs(tokenizer, retriever.tokenizer)
            self.assertEqual(len(text), len(image))
            self.assertEqual(image, [None])
            return SimpleNamespace(
                last_hidden_state=torch.tensor([[[1., 0.], [0., 1.], [99., 99.]]]),
                attention_mask=torch.tensor([[1, 1, 0]]),
            )

        retriever.model = forward
        out = retriever.encode_queries(["Which page contains the survey?"])
        np.testing.assert_allclose(out, np.array([[1., 2.]]) / np.sqrt(5), rtol=1e-6)
