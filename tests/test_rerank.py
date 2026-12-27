import unittest
from unittest.mock import Mock

from eval.reranking.rerank import permutation_pipeline


class RerankTest(unittest.TestCase):
    def test_small_window_stops_retrying_and_keeps_original_order(self):
        documents = [{"content": str(i)} for i in range(4)]
        item = {"query": "example", "documents": documents.copy()}
        model = Mock()
        # A successful fourth response also bounds this test on a broken retry loop.
        model.safe_completion.side_effect = [
            ValueError("too long") for _ in range(3)
        ] + [{"finish_reason": "stop", "content": "[2] > [1]"}]

        result = permutation_pipeline(model, item, 0, 4, "title_abstract")

        self.assertEqual(model.safe_completion.call_count, 3)
        self.assertEqual(result["documents"], documents)

    def test_empty_window_skips_request(self):
        model = Mock()
        model.safe_completion.return_value = {"finish_reason": "stop", "content": ""}
        item = {"query": "example", "documents": []}

        permutation_pipeline(model, item, 0, 0, "title_abstract")

        model.safe_completion.assert_not_called()
