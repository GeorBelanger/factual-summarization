"""
CiteXtral: Self-labeling multi-cycle fine-tuning for citation-aware summarization.

Extends MixtralSumm with a semi-supervised training loop that generates
pseudo-labels on unlabeled dialogues, scores them with an assessment model
(Mixtral or GPT-4), filters by confidence threshold, and fine-tunes on the
accepted examples. This cycle repeats for `num_cycles` iterations.
"""

import json
import os
from copy import copy
from datetime import datetime

import numpy as np
import scipy
import torch
import transformers
from datasets import Dataset, concatenate_datasets
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
)
from transformers.trainer_callback import EarlyStoppingCallback

import evaluate

from factsumm.models.mixtralsumm import MixtralSumm
from factsumm.utils import concatenate_dialog

rouge = evaluate.load("rouge")


class CiteXtral(MixtralSumm):
    """
    Citation-aware Mixtral with self-labeling training cycles.

    Training proceeds in `num_cycles` iterations. Each cycle:
    1. Generates pseudo-labeled summaries for unlabeled dialogues using the
       current fine-tuned model.
    2. Scores each pseudo-label with an assessment model (Mixtral or GPT-4)
       using an additive rubric, producing a normalized confidence score.
    3. Filters to examples exceeding `confidence_threshold`.
    4. Combines accepted pseudo-labels with the original labeled training set.
    5. Fine-tunes the model for `max_steps` steps using LoRA + PEFT.

    ROUGE metrics are computed on the validation split at each eval checkpoint.
    """

    def __init__(self) -> None:
        super().__init__()
        self.model_name = "citeXtral"

        # Override to use the no-few-shot prompt (model was trained this way)
        no_few_shot_prompt = self._read_prompt(
            "prompts/extsum_absum_prompt_no_few_shot_v2.txt"
        ) or self._read_prompt("prompts/extsum_absum_prompt_no_few_shot.txt")

        self.extractive_abstractive_prompt_no_few_shot = no_few_shot_prompt
        self.extractive_abstractive_prompt = no_few_shot_prompt

        self._init_assessment_client()

    def _read_prompt(self, path: str) -> str:
        if os.path.exists(path):
            with open(path, "r") as f:
                return f.read()
        return ""

    def _init_assessment_client(self) -> None:
        """
        Initialize the GPT-based assessment agent if assessment_model is 'gpt'.
        Lazy initialization — only called when assessment_model is known at training time.
        """
        self._gpt_agent = None

    def _get_gpt_agent(self):
        """Lazily initialize the GPT assessment agent (avoids import errors at load time)."""
        if self._gpt_agent is None:
            try:
                from langchain import hub
                from langchain.agents import AgentExecutor, create_openai_functions_agent
                from langchain_community.tools.tavily_search import TavilySearchResults
                from langchain_openai import ChatOpenAI

                tools = [TavilySearchResults(max_results=1)]
                prompt = hub.pull("hwchase17/openai-functions-agent")
                llm = ChatOpenAI(model="gpt-4")
                agent = create_openai_functions_agent(llm, tools, prompt)
                self._gpt_agent = AgentExecutor(
                    agent=agent,
                    tools=tools,
                    verbose=True,
                    handle_parsing_errors=True,
                )
            except ImportError as e:
                raise ImportError(
                    "GPT assessment requires langchain and langchain-openai. "
                    f"Install them with: pip install langchain langchain-openai langchain-community. Error: {e}"
                )
        return self._gpt_agent

    def decode_predictions_and_labels(self, eval_pred) -> tuple:
        """
        Decode model logits and label token IDs to text strings for ROUGE computation.

        Parameters
        ----------
        eval_pred : EvalPrediction
            HuggingFace trainer evaluation prediction object.

        Returns
        -------
        tuple of (list of str, list of str)
            (decoded_predictions, decoded_labels)
        """
        predictions, labels = eval_pred
        decoded_predictions = []
        for prediction in predictions:
            argmax_ids = np.argmax(
                scipy.special.softmax(prediction, axis=-1), axis=-1
            )
            decoded_string = self.tokenizer.decode(argmax_ids)
            clean = decoded_string.split("vspace")[-1].strip()
            decoded_predictions.append(clean)

        decoded_labels = self.tokenizer.batch_decode(
            np.where(labels != -100, labels, self.tokenizer.pad_token_id)
        )
        return decoded_predictions, decoded_labels

    def invoke_assessment(self, response: str, dialogue: str) -> tuple:
        """
        Score a pseudo-labeled summary using an additive rubric.

        The rubric awards points for:
        - Conciseness of the extractive summary (<=10 sentences)
        - Faithfulness of abstractive sentences to cited extractive lines
        - Abstractiveness (not just copying the extractive lines)
        - Correct application of semantic tags (ISSUE, RESOLUTION, etc.)

        The assessment model is asked to emit a 'Normalized Score: <value>'
        where value is a float in [0, 1].

        Parameters
        ----------
        response : str
            The model-generated extractive+abstractive summary to assess.
        dialogue : str
            The original dialogue the summary was generated for.

        Returns
        -------
        tuple of (float, str)
            (normalized_confidence_score, raw_assessment_output)
        """
        criterion = (
            "Review the user's question and the corresponding response using the "
            "additive scoring system described below. Points are accumulated based "
            "on the satisfaction of each criterion.\n"
            "- Add 1 point if the Extractive Summary contains only the most important "
            "sentences taken from the original dialogue. Give 0 points if more than "
            "10 sentences are extracted.\n"
            "- For each sentence in the Abstractive Summary, add another point if it "
            "is supported by the referenced sentences of the Extractive Summary.\n"
            "- For each sentence in the Abstractive summary, award another point if it "
            "is abstracting the referenced sentences of the Extractive Summary and not "
            "just copying them.\n"
            "- For each sentence in the Abstractive Summary, award another point if the "
            "tags amongst ISSUE, FEEDBACK, QUESTION, RESOLUTION, RESOLUTION STEP, "
            "DEFLECTION, or WORKAROUND have been appropriately applied."
        )

        score_question = (
            "After examining the user's instruction and the response:\n"
            "- Briefly justify your total score, up to 100 words.\n"
            "- Explicitly say when any point is not given and explain why.\n"
            "- Divide the total score by the maximum possible score to obtain a "
            "normalized score between 0 and 1.\n"
            "- Conclude with the normalized score using the format: "
            "'Normalized Score: <normalized score>'\n"
            "To evaluate the response in alignment with this additive scoring model, "
            "we'll systematically attribute points based on the outlined criteria."
        )

        eval_prompt = (
            "Original dialogue\n\n"
            + dialogue
            + "\n\nUser: "
            + criterion
            + " \n\n<response>"
            + response
            + "</response>"
            + score_question
        )

        assessment_model = getattr(self, "assessment_model", "gpt")

        if assessment_model == "mixtral":
            model_input = self.eval_tokenizer(
                eval_prompt,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
            )
            model_input = model_input.to("cuda")
            self.model.eval()
            with torch.no_grad():
                output = self.model.generate(
                    **model_input,
                    max_new_tokens=getattr(self, "max_new_tokens", 450),
                )
                outputs = self.eval_tokenizer.batch_decode(
                    output,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
            assessment_output = outputs[0]

        elif assessment_model == "gpt":
            agent_executor = self._get_gpt_agent()
            result = agent_executor.invoke({"input": eval_prompt})
            assessment_output = result["output"]
        else:
            raise ValueError(f"Unknown assessment_model: {assessment_model}")

        # Parse normalized score from the assessment output
        ratio = 0.0
        try:
            fraction_str = (
                assessment_output.split("Normalized Score:")[-1]
                .strip()
                .split("\n")[0]
            )
            if "/" in fraction_str:
                num, denom = map(float, fraction_str.split("/"))
                ratio = num / denom
            else:
                ratio = float(fraction_str)
        except (ValueError, IndexError):
            try:
                fraction_str = (
                    assessment_output.split("Normalized Score is")[-1]
                    .strip()
                    .split("\n")[0]
                    .strip(".")
                )
                if "</normalize score>" in fraction_str:
                    fraction_str = fraction_str.split("</normalize score>")[0]
                if "/" in fraction_str:
                    num, denom = map(float, fraction_str.split("/"))
                    ratio = num / denom
                else:
                    ratio = float(fraction_str)
            except (ValueError, IndexError):
                ratio = 0.0

        return ratio, assessment_output

    def train(self) -> None:
        """
        Multi-cycle self-labeling fine-tuning loop.

        For each cycle:
        1. Generates pseudo-labels on unlabeled dialogues (with caching to disk).
        2. Scores pseudo-labels with the assessment model (with caching to disk).
        3. Filters by confidence threshold.
        4. Combines high-confidence pseudo-labels with the labeled training set.
        5. Fine-tunes with LoRA using the HuggingFace Trainer + ROUGE compute_metrics.
        6. Applies early stopping based on validation loss.

        All intermediate responses, assessments, and confidence scores are saved
        to `self.self_labeled_path` to enable resumption across interruptions.
        """
        base_path = (
            getattr(self, "base_data_path_local", ".")
            if getattr(self, "local_run", False)
            else getattr(self, "base_data_path_remote", ".")
        )

        project = "tweetsum-finetune"
        base_model_name = "mixtral_extabs_prompt"
        run_name = (
            getattr(self, "save_dir", "run")
            + "-"
            + project
            + "-"
            + base_model_name
        )
        self.output_dir = os.path.join(base_path, "runs", run_name)
        os.makedirs(self.output_dir, exist_ok=True)

        # Load the initial fine-tuned checkpoint if available
        if os.path.exists(self.output_dir):
            checkpoints = sorted(
                [f for f in os.listdir(self.output_dir) if f.startswith("checkpoint")]
            )
            if checkpoints:
                checkpoint_path = os.path.join(self.output_dir, checkpoints[-1])
                print(f"Loading adapter from checkpoint: {checkpoint_path}")
                self.model.load_adapter(checkpoint_path)
        elif hasattr(self, "checkpoint_path"):
            self.model.load_adapter(self.checkpoint_path)

        if getattr(self, "skip_training", False):
            return

        self.extractive_abstractive_prompt = self.extractive_abstractive_prompt_no_few_shot

        for cycle_number in range(int(getattr(self, "num_cycles", 1))):
            self.cycle_number = cycle_number
            print(f"\n=== Self-labeling cycle {cycle_number + 1} / {self.num_cycles} ===")

            examples_to_label = self.init_unlabeled_dataset()
            examples_to_label = examples_to_label[
                : int(getattr(self, "unlabeled_examples_to_consider", 100))
            ]

            cycle_dir = os.path.join(
                getattr(self, "self_labeled_path", self.output_dir),
                f"self_labeled_responses_cycle_number_{cycle_number}",
            )
            os.makedirs(cycle_dir, exist_ok=True)

            # --- Step 1: Generate pseudo-labels (with caching) ---
            self_labeled_responses = []
            dialogues = []
            for i, example in enumerate(examples_to_label):
                response_path = os.path.join(cycle_dir, f"{i}_response.json")
                dialog_path = os.path.join(cycle_dir, f"{i}_dialog.json")

                if os.path.exists(response_path) and os.path.exists(dialog_path):
                    with open(response_path) as f:
                        self_labeled_responses.append(json.load(f))
                    with open(dialog_path) as f:
                        dialogues.append(json.load(f))
                else:
                    dialog = concatenate_dialog(example)
                    response = self.invoke_extsum_abssum(dialog)
                    self_labeled_responses.append(response)
                    dialogues.append(dialog)
                    with open(response_path, "w") as f:
                        json.dump(response, f)
                    with open(dialog_path, "w") as f:
                        json.dump(dialog, f)

            # --- Step 2: Score pseudo-labels with assessment model (with caching) ---
            assessment_model = getattr(self, "assessment_model", "gpt")
            if assessment_model == "mixtral":
                # Reload base model for unbiased assessment
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.base_model_id,
                    quantization_config=self.bnb_config,
                    device_map="auto",
                )

            self_labeled_confidences = []
            self_labeled_assessments = []
            self_labeled_dialogs = []

            for j, (dialogue, response) in enumerate(
                zip(dialogues, self_labeled_responses)
            ):
                assessment_path = os.path.join(cycle_dir, f"{j}_assessment.json")
                confidence_path = os.path.join(cycle_dir, f"{j}_confidence.json")

                if os.path.exists(assessment_path) and os.path.exists(confidence_path):
                    with open(assessment_path) as f:
                        self_labeled_assessments.append(json.load(f))
                    with open(confidence_path) as f:
                        self_labeled_confidences.append(json.load(f))
                    self_labeled_dialogs.append(dialogue)
                else:
                    confidence, assessment = self.invoke_assessment(response, dialogue)
                    self_labeled_confidences.append(confidence)
                    self_labeled_assessments.append(assessment)
                    self_labeled_dialogs.append(dialogue)
                    with open(assessment_path, "w") as f:
                        json.dump(assessment, f)
                    with open(confidence_path, "w") as f:
                        json.dump(confidence, f)

            # --- Step 3: Filter by confidence threshold ---
            confidence_threshold = float(
                getattr(self, "confidence_threshold", 0.8)
            )
            top_idx = [
                k
                for k, conf in enumerate(self_labeled_confidences)
                if conf > confidence_threshold
            ]
            top_responses = [self_labeled_responses[m] for m in top_idx]
            top_dialogs = [self_labeled_dialogs[n] for n in top_idx]

            print(
                f"Cycle {cycle_number}: {len(top_responses)} / {len(self_labeled_responses)} "
                f"pseudo-labels accepted (threshold={confidence_threshold})"
            )

            with open(os.path.join(cycle_dir, "number_accepted_sl.txt"), "w") as f:
                f.write(str(len(top_responses)))

            # --- Step 4: Reload fine-tuned model and prepare LoRA for this cycle ---
            if assessment_model == "mixtral":
                self.model.load_adapter(getattr(self, "checkpoint_path", self.output_dir))

            self.model.gradient_checkpointing_enable()
            self.model = prepare_model_for_kbit_training(self.model)

            lora_config = LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "out_proj",
                    "w1",
                    "w2",
                    "w3",
                    "lm_head",
                ],
                bias="none",
                lora_dropout=0.05,
                task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(self.model, lora_config)

            if torch.cuda.device_count() > 1:
                self.model.is_parallelizable = True
                self.model.model_parallel = True

            # --- Step 5: Build combined dataset (labeled + accepted pseudo-labels) ---
            pseudo_dataset = Dataset.from_dict(
                {
                    "response": top_responses,
                    "dialogue": top_dialogs,
                }
            )
            tokenized_pseudo = pseudo_dataset.map(
                self.generate_and_tokenize_training_prompt_for_unlabeled
            )

            self.init_train_dataset()
            combined_train = concatenate_datasets(
                [self.tokenized_train_dataset, tokenized_pseudo]
            )

            # --- Step 6: Fine-tune with ROUGE compute_metrics ---
            def compute_metrics(eval_pred):
                decoded_preds, decoded_labels = self.decode_predictions_and_labels(
                    eval_pred
                )
                result = rouge.compute(
                    predictions=decoded_preds, references=decoded_labels
                )
                predictions, _ = eval_pred
                pred_lens = [
                    np.count_nonzero(p != self.tokenizer.pad_token_id)
                    for p in predictions
                ]
                result["gen_len"] = float(np.mean(pred_lens))
                return {k: round(v, 4) for k, v in result.items()}

            cycle_run_name = (
                run_name
                + f"-cycle{cycle_number}-"
                + datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
            )
            training_args = transformers.TrainingArguments(
                output_dir=self.output_dir,
                warmup_steps=5,
                per_device_train_batch_size=int(
                    getattr(self, "per_device_train_batch_size", 1)
                ),
                per_device_eval_batch_size=int(
                    getattr(self, "per_device_eval_batch_size", 1)
                ),
                gradient_checkpointing=True,
                gradient_accumulation_steps=4,
                max_steps=int(getattr(self, "max_steps", 1000)),
                learning_rate=float(getattr(self, "learning_rate", 2e-5)),
                logging_steps=int(getattr(self, "logging_steps", 10)),
                fp16=True,
                optim="paged_adamw_8bit",
                logging_dir="./logs",
                save_strategy="steps",
                save_steps=int(getattr(self, "save_steps", 100)),
                eval_steps=int(getattr(self, "eval_steps", 100)),
                do_eval=True,
                report_to="wandb",
                load_best_model_at_end=True,
                run_name=cycle_run_name,
                evaluation_strategy="steps",
            )

            self.trainer = transformers.Trainer(
                model=self.model,
                train_dataset=combined_train,
                eval_dataset=self.tokenized_val_dataset,
                tokenizer=self.tokenizer,
                compute_metrics=compute_metrics,
                args=training_args,
                data_collator=DataCollatorForLanguageModeling(
                    tokenizer=self.tokenizer, mlm=False
                ),
            )

            early_stopping = EarlyStoppingCallback(
                early_stopping_patience=int(
                    getattr(self, "early_stopping_patience", 3)
                )
            )
            self.trainer.add_callback(early_stopping)
            self.model.config.use_cache = False

            self.trainer.train()
            print(f"Cycle {cycle_number} training complete.")

    def generate_and_tokenize_training_prompt_for_unlabeled(
        self, data_point: dict
    ) -> dict:
        """
        Format and tokenize a pseudo-labeled (unlabeled) training example.

        Uses the no-few-shot prompt with the dialogue and the model-generated
        response as the supervised target.

        Parameters
        ----------
        data_point : dict
            Dict with 'dialogue' (str) and 'response' (str) keys.

        Returns
        -------
        dict
            Tokenized result with 'input_ids', 'attention_mask', and 'labels'.
        """
        full_prompt = (
            self.extractive_abstractive_prompt_no_few_shot
            + " \n\n"
            + data_point["dialogue"]
            + "\n\n"
            + "Extractive Summary and Abstractive Summary with References and Tags:"
            + "\n"
            + data_point["response"]
        )
        return self.tokenize(full_prompt)
