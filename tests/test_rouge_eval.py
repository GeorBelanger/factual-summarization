"""Tests for factsumm.metrics.rouge_eval.RougeEval."""

import pandas as pd
import pytest

from factsumm.metrics.rouge_eval import RougeEval


def _make_row(pred_ext, pred_abs, abs_summary, ext_summary):
    """Helper to build a single-row DataFrame for RougeEval.evaluate."""
    return pd.DataFrame(
        [
            {
                "handled_predicted_extractive_summaries": pred_ext,
                "handled_predicted_abstractive_summaries": pred_abs,
                "abstractive_summary": abs_summary,
                "extractive_summary": ext_summary,
            }
        ]
    )


DIALOGUE_TURNS = [{"sentences": ["Agent: Hello.", "Customer: My order is late."]}]


class TestRougeEvalInit:
    def test_creates_scorer(self):
        evaluator = RougeEval()
        assert evaluator.scorer is not None


class TestRougeEvalEvaluate:
    def setup_method(self):
        self.evaluator = RougeEval()

    def test_perfect_match_returns_high_f1(self):
        text = "the customer reported a late order"
        df = _make_row(
            pred_ext=text,
            pred_abs=text,
            abs_summary=[{"line": text}],
            ext_summary=DIALOGUE_TURNS,
        )
        result = self.evaluator.evaluate(df)
        # 9-tuple
        assert len(result) == 9
        # abstractive ROUGE-1 F1 (index 3, position 2 in tuple) should be 1.0
        _, _, f1 = result[3]
        assert f1 == pytest.approx(1.0)

    def test_empty_dataframe_raises(self):
        df = pd.DataFrame(
            columns=[
                "handled_predicted_extractive_summaries",
                "handled_predicted_abstractive_summaries",
                "abstractive_summary",
                "extractive_summary",
            ]
        )
        with pytest.raises(ValueError, match="empty"):
            self.evaluator.evaluate(df)

    def test_returns_nine_tuples(self):
        df = _make_row(
            pred_ext="agent helped customer",
            pred_abs="the customer was helped",
            abs_summary=[{"line": "the agent resolved the issue"}],
            ext_summary=DIALOGUE_TURNS,
        )
        result = self.evaluator.evaluate(df)
        assert len(result) == 9
        for item in result:
            assert len(item) == 3  # (precision, recall, f1)

    def test_scores_are_floats_in_range(self):
        df = _make_row(
            pred_ext="agent helped customer with order",
            pred_abs="the customer reported a missing order and agent helped",
            abs_summary=[{"line": "agent resolved the missing order issue"}],
            ext_summary=DIALOGUE_TURNS,
        )
        result = self.evaluator.evaluate(df)
        for precision, recall, f1 in result:
            assert 0.0 <= precision <= 1.0
            assert 0.0 <= recall <= 1.0
            assert 0.0 <= f1 <= 1.0

    def test_abstractive_summary_as_plain_strings(self):
        """abs_summary can also be a list of strings (not dicts)."""
        df = _make_row(
            pred_ext="agent helped",
            pred_abs="customer was helped",
            abs_summary=["the agent resolved the issue"],
            ext_summary=DIALOGUE_TURNS,
        )
        result = self.evaluator.evaluate(df)
        assert len(result) == 9

    def test_multiple_rows_averages(self):
        rows = [
            {
                "handled_predicted_extractive_summaries": "agent helped customer",
                "handled_predicted_abstractive_summaries": "agent helped",
                "abstractive_summary": [{"line": "agent helped customer"}],
                "extractive_summary": DIALOGUE_TURNS,
            },
            {
                "handled_predicted_extractive_summaries": "order was delayed",
                "handled_predicted_abstractive_summaries": "order late",
                "abstractive_summary": [{"line": "order was delayed two weeks"}],
                "extractive_summary": DIALOGUE_TURNS,
            },
        ]
        df = pd.DataFrame(rows)
        result = self.evaluator.evaluate(df)
        assert len(result) == 9
        for precision, recall, f1 in result:
            assert 0.0 <= f1 <= 1.0
