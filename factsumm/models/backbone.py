"""
Backbone base class for all summarization models.

Provides shared functionality for dataset initialization, training prompt
formatting, prediction loops, and ROUGE-based evaluation.
"""

import os
import json
import random

import pandas as pd
import torch

from factsumm.utils import (
    handle_extractive_predictions,
    handle_abstractive_predictions,
    handle_reference_predictions,
    handle_tag_predictions,
    concatenate_dialog,
)
from factsumm.metrics.rouge_eval import RougeEval


class Backbone:
    """
    Abstract base class for factual summarization models.

    Subclasses implement `invoke_extsum_abssum` and `train`. This class
    provides shared dataset initialization, prediction loops, and evaluation.
    """

    def evaluate(self) -> None:
        """
        Run prediction (if configured) and compute ROUGE metrics.

        Saves average ROUGE scores for both extractive and abstractive
        summaries to `<output_dir>/ave_rouge_scores.txt`.
        """
        if self.do_predict:
            self.predict()

        self.pandas_dataset["predicted_tags"] = handle_tag_predictions(
            self.pandas_dataset
        )
        self.pandas_dataset["dialog_formatted"] = self.pandas_dataset[
            "dialog_formatted"
        ].apply(concatenate_dialog)

        rouge_evaluator = RougeEval()
        (
            avg_rouge1_extractive,
            avg_rouge2_extractive,
            avg_rougeL_extractive,
            avg_rouge1_abstractive,
            avg_rouge2_abstractive,
            avg_rougeL_abstractive,
            avg_rouge1_extsum_on_ext_gt,
            avg_rouge2_extsum_on_ext_gt,
            avg_rougeL_extsum_on_ext_gt,
        ) = rouge_evaluator.evaluate(self.pandas_dataset)

        os.makedirs(self.output_dir, exist_ok=True)
        with open(os.path.join(self.output_dir, "ave_rouge_scores.txt"), "w") as f:
            f.write(
                f"avg_rouge1_extractive: {avg_rouge1_extractive}\n"
                f"avg_rouge2_extractive: {avg_rouge2_extractive}\n"
                f"avg_rougeL_extractive: {avg_rougeL_extractive}\n"
                f"avg_rouge1_abstractive: {avg_rouge1_abstractive}\n"
                f"avg_rouge2_abstractive: {avg_rouge2_abstractive}\n"
                f"avg_rougeL_abstractive: {avg_rougeL_abstractive}\n"
                f"avg_rouge1_extsum_on_ext_gt: {avg_rouge1_extsum_on_ext_gt}\n"
                f"avg_rouge2_extsum_on_ext_gt: {avg_rouge2_extsum_on_ext_gt}\n"
                f"avg_rougeL_extsum_on_ext_gt: {avg_rougeL_extsum_on_ext_gt}\n"
            )

        print(f"Results saved to {self.output_dir}/ave_rouge_scores.txt")

    def predict(self) -> None:
        """
        Run inference over the test dataset and save predictions to CSV.

        For each dialogue in `self.test_dataset`, calls `invoke_extsum_abssum`
        to produce a joint extractive+abstractive output, then parses and
        stores the results. The final DataFrame is saved as `predicted_summaries.csv`.
        """
        extsum_summaries = []
        abssum_summaries = []

        for i, dialog in enumerate(self.test_dataset["dialog_formatted"]):
            dialog_concatenated = concatenate_dialog(dialog)

            extsum_abssum_response = self.invoke_extsum_abssum(dialog_concatenated)
            print(f"[{i+1}/{len(self.test_dataset)}] {extsum_abssum_response[:120]}...")

            if "\n\n" in extsum_abssum_response:
                parts = extsum_abssum_response.split("\n\n")
                if len(parts[0]) > 10:
                    extsum_summaries.append(parts[0])
                    abssum_summaries.append(parts[1] if len(parts) > 1 else parts[0])
                else:
                    extsum_summaries.append(parts[1] if len(parts) > 1 else parts[0])
                    abssum_summaries.append(parts[2] if len(parts) > 2 else parts[-1])
            else:
                extsum_summaries.append(extsum_abssum_response)
                abssum_summaries.append(extsum_abssum_response)

        self.predicted_extractive_summaries = extsum_summaries
        self.predicted_abstractive_summaries = abssum_summaries

        if isinstance(self.test_dataset, pd.DataFrame):
            self.pandas_dataset = self.test_dataset
        else:
            self.pandas_dataset = self.test_dataset.to_pandas()

        self.pandas_dataset["raw_predicted_extractive_summaries"] = (
            self.predicted_extractive_summaries
        )
        self.pandas_dataset["raw_predicted_abstractive_summaries"] = (
            self.predicted_abstractive_summaries
        )
        self.pandas_dataset["predicted_line_references"] = handle_reference_predictions(
            self.pandas_dataset
        )
        self.pandas_dataset["predicted_tags"] = handle_tag_predictions(
            self.pandas_dataset
        )
        self.pandas_dataset["handled_predicted_extractive_summaries"] = (
            handle_extractive_predictions(self.pandas_dataset)
        )
        self.pandas_dataset["handled_predicted_abstractive_summaries"] = (
            handle_abstractive_predictions(self.pandas_dataset)
        )

        os.makedirs(self.output_dir, exist_ok=True)
        out_path = os.path.join(self.output_dir, "predicted_summaries.csv")
        self.pandas_dataset.to_csv(out_path, index=False)
        print(f"Predictions saved to {out_path}")

    def init_dataset(self) -> None:
        """
        Tokenize both train and test datasets using the current prompt template.

        Sets `self.tokenized_train_dataset` and `self.tokenized_val_dataset`.
        """
        self.tokenized_train_dataset = self.train_dataset.map(
            self.generate_and_tokenize_prompt2
        )
        self.tokenized_val_dataset = self.test_dataset.map(
            self.generate_and_tokenize_prompt2
        )

    def init_train_dataset(self) -> None:
        """
        Split the training dataset 80/20 and tokenize both splits.

        Uses `generate_and_tokenize_training_prompt` to format examples
        with numbered extractive summaries and cited abstractive summaries.
        """
        self.split_train_dataset = self.train_dataset.train_test_split(
            test_size=0.2, shuffle=True, seed=42
        )
        self.tokenized_train_dataset = self.split_train_dataset["train"].map(
            self.generate_and_tokenize_training_prompt
        )
        self.tokenized_val_dataset = self.split_train_dataset["test"].map(
            self.generate_and_tokenize_training_prompt
        )

    def generate_and_tokenize_training_prompt(self, data_point: dict) -> dict:
        """
        Format a labeled training example and tokenize it.

        Combines the no-few-shot prompt, the dialogue, and the labeled
        extractive + abstractive summaries into a single sequence.

        Parameters
        ----------
        data_point : dict
            A single dataset row with 'dialog_formatted', 'extractive_summary',
            and 'abstractive_summary' keys.

        Returns
        -------
        dict
            Tokenized result with 'input_ids', 'attention_mask', and 'labels'.
        """
        dialog_formatted, extsum_string, absum_string = self.format_text_for_training(
            data_point
        )
        full_prompt = (
            self.extractive_abstractive_prompt_no_few_shot
            + " \n\n"
            + dialog_formatted
            + "\n\n"
            + "Extractive Summary and Abstractive Summary with References and Tags:"
            + "\n"
            + extsum_string
            + "\n"
            + absum_string
        )
        return self.tokenize(full_prompt)

    def format_text_for_training(self, data_point: dict) -> tuple:
        """
        Format a labeled data point into numbered extractive and cited abstractive strings.

        Extractive lines are numbered (e.g. '1.- Agent: ...'). Abstractive lines
        include inline citation groups and semantic tags (e.g. 'Summary text {1,2} {ISSUE}').

        Parameters
        ----------
        data_point : dict
            A dataset row with structured 'extractive_summary' and 'abstractive_summary'.

        Returns
        -------
        tuple of (str, str, str)
            (dialog_formatted, extsum_string_with_numbers, absum_string_with_refs_and_tags)
        """
        dialog_formatted = concatenate_dialog(data_point["dialog_formatted"])

        extsum_list = []
        for i, extsum in enumerate(data_point["extractive_summary"]):
            extsum_list.append(f"{i+1}.- {' '.join(extsum['sentences'])}")
        extsum_string = "\n".join(extsum_list)

        absum_list = []
        for abs_sum in data_point["abstractive_summary"]:
            line_ids_str = ",".join(
                [str(lid + 1) for lid in abs_sum["line_ids"]]
            )
            absum_list.append(
                abs_sum["line"]
                + " {"
                + line_ids_str
                + "} {"
                + abs_sum["tag"]
                + "}"
            )
        absum_string = "\n".join(absum_list)

        return dialog_formatted, extsum_string, absum_string

    def invoke_extsum_abssum(self, dialogue: str) -> str:
        """
        Run model inference to produce a joint extractive+abstractive summary.

        Must be implemented by subclasses. Takes a raw dialogue string and
        returns the model's full text output.

        Parameters
        ----------
        dialogue : str
            Newline-separated dialogue turns.

        Returns
        -------
        str
            Model output containing both extractive and abstractive summaries.
        """
        raise NotImplementedError("Subclasses must implement invoke_extsum_abssum")

    def concatenate_texts(self, data_point: dict) -> tuple:
        """
        Concatenate dialog turns and flatten extractive and abstractive summary structures.

        Parameters
        ----------
        data_point : dict
            A dataset row with 'dialog_formatted', 'extractive_summary',
            and 'abstractive_summary' keys.

        Returns
        -------
        tuple of (str, str, str)
            (dialog_formatted, extractive_summary_flat, abstractive_summary_flat)
        """
        dialog_formatted = concatenate_dialog(data_point["dialog_formatted"])

        all_extsums = []
        for ext_sum in data_point["extractive_summary"]:
            all_extsums.extend(ext_sum["sentences"])
        extractive_summary = " ".join(all_extsums)

        all_absums = []
        for abs_sum in data_point["abstractive_summary"]:
            all_absums.extend(abs_sum["line"])
        abstractive_summary = " ".join(all_absums)

        return dialog_formatted, extractive_summary, abstractive_summary

    def generate_and_tokenize_prompt2(self, data_point: dict) -> dict:
        """
        Format a data point for few-shot inference (not training) and tokenize.

        Parameters
        ----------
        data_point : dict
            A dataset row.

        Returns
        -------
        dict
            Tokenized result.
        """
        if isinstance(data_point["dialog_formatted"], list):
            dialog_formatted, extractive_summary, abstractive_summary = (
                self.concatenate_texts(data_point)
            )
        else:
            dialog_formatted = data_point["dialog_formatted"]
            extractive_summary = data_point.get("extractive_summaries_abhay", "")
            abstractive_summary = data_point.get("abstractive_summaries_generic_abhay", "")

        full_prompt = (
            self.extractive_abstractive_prompt
            + " \n\n"
            + dialog_formatted
            + "\n\n"
            + "Extractive Summary and Abstractive Summary with References and Tags:"
            + "\n"
            + extractive_summary
            + "\n"
            + abstractive_summary
        )
        return self.tokenize(full_prompt)

    def init_unlabeled_dataset(self) -> list:
        """
        Load unlabeled dialogue turns from disk for self-labeling.

        Expects a 'list_of_unlabeled_turns.json' file in the working directory.

        Returns
        -------
        list
            Shuffled list of unlabeled dialogue turn structures.
        """
        with open("list_of_unlabeled_turns.json", "r") as file:
            list_of_unlabeled_turns = json.load(file)
        random.shuffle(list_of_unlabeled_turns)
        return list_of_unlabeled_turns
