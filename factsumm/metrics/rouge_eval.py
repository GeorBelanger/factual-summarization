"""
ROUGE evaluation for both extractive and abstractive summary outputs.

Computes ROUGE-1, ROUGE-2, and ROUGE-L precision, recall, and F1 for
predicted summaries against ground-truth references in a predictions DataFrame.
"""

from rouge_score import rouge_scorer

from factsumm.utils import clean_extractive_summaries, concatenate_dialog


class RougeEval:
    """
    Evaluator that computes ROUGE-1, ROUGE-2, and ROUGE-L for a predictions DataFrame.

    Scores are computed for:
    - Predicted extractive summaries vs. abstractive ground truth
    - Predicted abstractive summaries vs. abstractive ground truth
    - Predicted extractive summaries vs. extractive ground truth
    """

    def __init__(self) -> None:
        self.scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )

    def evaluate(self, dataframe) -> tuple:
        """
        Compute average ROUGE scores across all rows in the predictions DataFrame.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Must contain:
            - 'abstractive_summary': list of dicts with 'line' key (or list of str)
            - 'extractive_summary': structured extractive ground truth
            - 'handled_predicted_extractive_summaries': cleaned predicted extractive text
            - 'handled_predicted_abstractive_summaries': cleaned predicted abstractive text

        Returns
        -------
        tuple of 9 elements:
            avg_rouge1_extractive, avg_rouge2_extractive, avg_rougeL_extractive,
            avg_rouge1_abstractive, avg_rouge2_abstractive, avg_rougeL_abstractive,
            avg_rouge1_extsum_on_ext_gt, avg_rouge2_extsum_on_ext_gt, avg_rougeL_extsum_on_ext_gt

            Each element is a (precision, recall, f1) tuple of averaged floats.
        """
        # Accumulators: (precision, recall, f1) for each metric and summary type
        totals = {
            "r1_ext": [0.0, 0.0, 0.0],
            "r2_ext": [0.0, 0.0, 0.0],
            "rL_ext": [0.0, 0.0, 0.0],
            "r1_abs": [0.0, 0.0, 0.0],
            "r2_abs": [0.0, 0.0, 0.0],
            "rL_abs": [0.0, 0.0, 0.0],
            "r1_ext_gt": [0.0, 0.0, 0.0],
            "r2_ext_gt": [0.0, 0.0, 0.0],
            "rL_ext_gt": [0.0, 0.0, 0.0],
        }
        num_rows = 0

        for index, row in dataframe.iterrows():
            num_rows += 1

            # Build abstractive reference string
            try:
                abs_reference = " ".join([a["line"] for a in row["abstractive_summary"]])
            except (TypeError, KeyError):
                abs_reference = " ".join(row["abstractive_summary"])

            # Build extractive reference string
            ext_reference = concatenate_dialog(row["extractive_summary"])

            scorer = rouge_scorer.RougeScorer(
                ["rouge1", "rouge2", "rougeL"], use_stemmer=True
            )
            pred_ext = dataframe["handled_predicted_extractive_summaries"][index]
            pred_abs = dataframe["handled_predicted_abstractive_summaries"][index]

            # Predicted extractive vs. abstractive ground truth
            ext_on_abs = scorer.score(pred_ext, abs_reference)
            # Predicted abstractive vs. abstractive ground truth
            abs_on_abs = scorer.score(pred_abs, abs_reference)
            # Predicted extractive vs. extractive ground truth
            ext_on_ext = scorer.score(pred_ext, ext_reference)

            for i, metric in enumerate(["rouge1", "rouge2", "rougeL"]):
                key_ext = ["r1_ext", "r2_ext", "rL_ext"][i]
                key_abs = ["r1_abs", "r2_abs", "rL_abs"][i]
                key_extgt = ["r1_ext_gt", "r2_ext_gt", "rL_ext_gt"][i]

                totals[key_ext][0] += ext_on_abs[metric].precision
                totals[key_ext][1] += ext_on_abs[metric].recall
                totals[key_ext][2] += ext_on_abs[metric].fmeasure

                totals[key_abs][0] += abs_on_abs[metric].precision
                totals[key_abs][1] += abs_on_abs[metric].recall
                totals[key_abs][2] += abs_on_abs[metric].fmeasure

                totals[key_extgt][0] += ext_on_ext[metric].precision
                totals[key_extgt][1] += ext_on_ext[metric].recall
                totals[key_extgt][2] += ext_on_ext[metric].fmeasure

        if num_rows == 0:
            raise ValueError("DataFrame is empty — cannot compute ROUGE scores.")

        def avg(key):
            return tuple(v / num_rows for v in totals[key])

        avg_rouge1_extractive = avg("r1_ext")
        avg_rouge2_extractive = avg("r2_ext")
        avg_rougeL_extractive = avg("rL_ext")
        avg_rouge1_abstractive = avg("r1_abs")
        avg_rouge2_abstractive = avg("r2_abs")
        avg_rougeL_abstractive = avg("rL_abs")
        avg_rouge1_extsum_on_ext_gt = avg("r1_ext_gt")
        avg_rouge2_extsum_on_ext_gt = avg("r2_ext_gt")
        avg_rougeL_extsum_on_ext_gt = avg("rL_ext_gt")

        print(
            f"ROUGE-1 abstractive: P={avg_rouge1_abstractive[0]:.4f} "
            f"R={avg_rouge1_abstractive[1]:.4f} F={avg_rouge1_abstractive[2]:.4f}"
        )
        print(
            f"ROUGE-2 abstractive: P={avg_rouge2_abstractive[0]:.4f} "
            f"R={avg_rouge2_abstractive[1]:.4f} F={avg_rouge2_abstractive[2]:.4f}"
        )
        print(
            f"ROUGE-L abstractive: P={avg_rougeL_abstractive[0]:.4f} "
            f"R={avg_rougeL_abstractive[1]:.4f} F={avg_rougeL_abstractive[2]:.4f}"
        )
        print(
            f"ROUGE-1 ext vs ext-GT: P={avg_rouge1_extsum_on_ext_gt[0]:.4f} "
            f"R={avg_rouge1_extsum_on_ext_gt[1]:.4f} F={avg_rouge1_extsum_on_ext_gt[2]:.4f}"
        )

        return (
            avg_rouge1_extractive,
            avg_rouge2_extractive,
            avg_rougeL_extractive,
            avg_rouge1_abstractive,
            avg_rouge2_abstractive,
            avg_rougeL_abstractive,
            avg_rouge1_extsum_on_ext_gt,
            avg_rouge2_extsum_on_ext_gt,
            avg_rougeL_extsum_on_ext_gt,
        )
