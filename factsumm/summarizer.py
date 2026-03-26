"""
Summarizer: Top-level orchestrator for model initialization, dataset loading,
training, and evaluation. Also serves as the CLI entry point.

Usage:
    python -m factsumm.summarizer \
        --model_name citeXtral \
        --dataset_name tweetsumm \
        --config_file configs/default.yaml
"""

import argparse
import json
import shutil

import pandas as pd
import yaml
from datasets import Dataset

from factsumm.utils import hash_dict


class Summarizer:
    """
    Orchestrates model selection, dataset loading, training, and evaluation.

    Reads a YAML config, creates a unique run directory from a hash of the
    config, initializes the appropriate model, and runs the train/evaluate loop.
    """

    def __init__(
        self,
        model_name: str,
        dataset_name: str,
        config_fname: str,
    ) -> None:
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.args = self.init_args(config_fname)
        self.train_dataset, self.test_dataset = self.init_dataset()
        self.model = self.init_model()
        self.set_model_args()

    def init_args(self, config_fname: str) -> dict:
        """
        Load YAML config and create a unique save directory from its hash.

        Parameters
        ----------
        config_fname : str
            Path to the YAML configuration file.

        Returns
        -------
        dict
            Parsed configuration dictionary.
        """
        self.config_file_path = config_fname
        with open(self.config_file_path, "r") as f:
            args = yaml.safe_load(f)
        exp_id = hash_dict(args)
        self.save_dir = f"{self.model_name}_{self.dataset_name}_{exp_id}"
        return args

    def init_model(self):
        """
        Instantiate the model class specified by `self.model_name`.

        Supported models:
        - 'mixtralsumm': MixtralSumm (base LoRA fine-tuning)
        - 'citeXtral': CiteXtral (self-labeling multi-cycle fine-tuning)

        Returns
        -------
        Backbone subclass instance
        """
        if self.model_name == "mixtralsumm":
            from factsumm.models.mixtralsumm import MixtralSumm
            return MixtralSumm()
        elif self.model_name == "citeXtral":
            from factsumm.models.citeXtral import CiteXtral
            return CiteXtral()
        else:
            raise ValueError(
                f"Unknown model_name: '{self.model_name}'. "
                "Supported: mixtralsumm, citeXtral"
            )

    def set_model_args(self) -> None:
        """
        Inject all config args and dataset references as attributes on the model.
        """
        for key, value in self.args.items():
            setattr(self.model, key, value)
        self.model.train_dataset = self.train_dataset
        self.model.test_dataset = self.test_dataset
        self.model.save_dir = self.save_dir

    def init_dataset(self) -> tuple:
        """
        Load the dataset specified by `self.dataset_name`.

        Supported datasets:
        - 'tweetsumm': TweetSumm benchmark from JSONL files
        - 'tweetsumm++': Extended TweetSumm with Toloka annotations

        Returns
        -------
        tuple of (train_dataset, test_dataset)
            HuggingFace Dataset objects (or None for train if not applicable).
        """
        if self.dataset_name == "tweetsumm":
            return self._load_tweetsumm()
        elif self.dataset_name in ("tweetsumm++", "tweetsumm++_toloka"):
            return self._load_tweetsumm_plus()
        else:
            raise ValueError(
                f"Unknown dataset_name: '{self.dataset_name}'. "
                "Supported: tweetsumm, tweetsumm++"
            )

    def _load_tweetsumm(self) -> tuple:
        """Load the TweetSumm dataset from JSONL files."""
        data_test = []
        data_training = []

        test_path = "data/tweetsumm/final_test_tweetsum.jsonl"
        train_path = "data/tweetsumm/final_train_tweetsum.jsonl"

        with open(test_path) as f:
            for line in f:
                data_test.append(json.loads(line.strip()))

        with open(train_path) as f:
            for line in f:
                try:
                    data_training.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue

        df_test = pd.DataFrame(data_test)
        df_train = pd.DataFrame(data_training)

        # Extract dialog turns and summaries
        df_train["dialog_formatted"] = [
            df_train["dialog"][i]["turns"] for i in range(len(df_train))
        ]
        df_test["dialog_formatted"] = [
            df_test["dialog"][i]["turns"] for i in range(len(df_test))
        ]

        extractive_summaries = []
        abstractive_summaries = []
        for i in range(len(df_test)):
            try:
                extractive_summaries.append(
                    df_test["summaries"][i]["extractive_summaries"][0]
                )
                abstractive_summaries.append(
                    df_test["summaries"][i]["abstractive_summaries"][0]
                )
            except (KeyError, IndexError):
                extractive_summaries.append("")
                abstractive_summaries.append("")

        df_test["extractive_summary"] = extractive_summaries
        df_test["abstractive_summary"] = abstractive_summaries
        df_test = df_test.head(self.args.get("num_examples_to_evaluate", 110))

        if self.args.get("hf_dataset_format", True):
            return Dataset.from_pandas(df_train), Dataset.from_pandas(df_test)
        return df_train, df_test

    def _load_tweetsumm_plus(self) -> tuple:
        """Load the TweetSumm++ (Toloka) dataset from JSON files."""
        with open("data/tweetsumm_plus/training_set_toloka.json") as f:
            training_set = json.load(f)
        with open("data/tweetsumm_plus/test_set_toloka.json") as f:
            test_set = json.load(f)

        df_train = pd.DataFrame(training_set).head(
            self.args.get("num_examples_to_train", 301)
        )
        df_test = pd.DataFrame(test_set).head(
            self.args.get("num_examples_to_evaluate", 110)
        )

        if self.args.get("hf_dataset_format", True):
            return Dataset.from_pandas(df_train), Dataset.from_pandas(df_test)
        return df_train, df_test

    def run(self) -> None:
        """
        Execute the full training and evaluation pipeline.

        Runs `model.train()`, copies the config to the output directory,
        then runs `model.evaluate()` to compute and save ROUGE scores.
        """
        self.model.train()

        if hasattr(self.model, "output_dir"):
            shutil.copy(self.config_file_path, self.model.output_dir)
            print(f"Config copied to {self.model.output_dir}")

        self.model.evaluate()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Factual Summarization — train and evaluate a summarization model"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        choices=["mixtralsumm", "citeXtral"],
        help="Model to use for training and inference.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        choices=["tweetsumm", "tweetsumm++"],
        help="Dataset to train and evaluate on.",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        required=True,
        help="Path to the YAML configuration file.",
    )

    args = parser.parse_args()
    summarizer = Summarizer(args.model_name, args.dataset_name, args.config_file)
    summarizer.run()


if __name__ == "__main__":
    main()
