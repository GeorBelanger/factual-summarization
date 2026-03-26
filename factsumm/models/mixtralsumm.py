"""
MixtralSumm: Mixtral-8x7B-Instruct with 4-bit quantization and LoRA fine-tuning
for joint extractive+abstractive summarization of customer support dialogues.
"""

import os
from datetime import datetime

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
)
from transformers.trainer_callback import EarlyStoppingCallback
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)

from factsumm.models.backbone import Backbone


class MixtralSumm(Backbone):
    """
    Mixtral-8x7B-Instruct fine-tuned with LoRA (PEFT) for joint
    extractive+abstractive summarization.

    Uses 4-bit NF4 quantization via bitsandbytes for memory-efficient
    loading, and trains LoRA adapters on the attention projections and
    MoE feed-forward layers.
    """

    def __init__(self) -> None:
        self.base_model_id = "mistralai/Mixtral-8x7B-Instruct-v0.1"
        self.max_length = 2000
        self.model_name = "mixtral"
        self.prompt_ending = (
            "Extractive Summary and Abstractive Summary with References and Tags:"
        )
        self.abssum_prompt_ending = "Abstractive Summary with References and Tags:"

        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            quantization_config=self.bnb_config,
            device_map="auto",
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_id,
            add_eos_token=True,
            add_bos_token=True,
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.eval_tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_id,
            add_bos_token=True,
            trust_remote_code=True,
        )
        self.eval_tokenizer.pad_token = self.eval_tokenizer.eos_token

        self._load_prompts()

    def _load_prompts(self) -> None:
        """Load prompt templates from the prompts/ directory."""
        prompt_dir = "prompts"

        def read_prompt(filename: str) -> str:
            path = os.path.join(prompt_dir, filename)
            if os.path.exists(path):
                with open(path, "r") as f:
                    return f.read()
            return ""

        self.extractive_prompt = read_prompt("extsum_prompt_2-shot_1.txt")
        self.abstractive_prompt = read_prompt("abssum_prompt_2-shot_1.txt")
        self.extractive_abstractive_prompt = read_prompt(
            "extsum_absum_prompt_2-shot_1.txt"
        )
        self.extractive_abstractive_prompt_no_few_shot = read_prompt(
            "extsum_absum_prompt_no_few_shot.txt"
        )
        self.abstractive_w_dialog_prompt = read_prompt(
            "abssum_w_dialogue_prompt_2-shot_1.txt"
        )

    def tokenize(self, prompt: str) -> dict:
        """
        Tokenize a prompt string with padding and truncation to max_length.

        Parameters
        ----------
        prompt : str
            The full formatted prompt string.

        Returns
        -------
        dict
            Tokenized tensors with 'input_ids', 'attention_mask', and 'labels'.
        """
        result = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )
        result["input_ids"] = result["input_ids"].squeeze(0)
        result["attention_mask"] = result["attention_mask"].squeeze(0)
        result["labels"] = result["input_ids"].clone()
        return result

    def train(self) -> None:
        """
        Fine-tune Mixtral-8x7B with LoRA using the HuggingFace Trainer.

        Applies gradient checkpointing, 4-bit quantization preparation,
        and LoRA adapter injection. Training uses paged_adamw_8bit optimizer,
        fp16 mixed precision, and WandB logging. Early stopping is applied
        based on evaluation loss with configurable patience.
        """
        self.max_length = getattr(self, "model_max_length", self.max_length)

        if getattr(self, "skip_training", False):
            self.init_dataset()
        else:
            self.init_train_dataset()

        base_path = getattr(self, "base_data_path_local" if getattr(self, "local_run", False) else "base_data_path_remote", ".")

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

        print(f"CUDA devices available: {torch.cuda.device_count()}")

        project = "tweetsum-finetune"
        base_model_name = f"mixtral_extabs_prompt-lr-{getattr(self, 'learning_rate', 2e-5)}"
        run_name = (
            getattr(self, "save_dir", "run")
            + "-"
            + project
            + "-"
            + base_model_name
            + "-"
            + datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        )
        self.output_dir = os.path.join(base_path, "runs", run_name)

        self.tokenizer.pad_token = self.tokenizer.eos_token

        training_args = transformers.TrainingArguments(
            output_dir=self.output_dir,
            warmup_steps=5,
            per_device_train_batch_size=int(getattr(self, "per_device_train_batch_size", 1)),
            per_device_eval_batch_size=int(getattr(self, "per_device_eval_batch_size", 1)),
            gradient_checkpointing=True,
            gradient_accumulation_steps=int(getattr(self, "gradient_accumulation_steps", 4)),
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
            run_name=f"{run_name}-{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}",
            evaluation_strategy="steps",
        )

        self.trainer = transformers.Trainer(
            model=self.model,
            train_dataset=self.tokenized_train_dataset,
            eval_dataset=self.tokenized_val_dataset,
            args=training_args,
            data_collator=DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer, mlm=False
            ),
        )

        early_stopping = EarlyStoppingCallback(
            early_stopping_patience=int(getattr(self, "early_stopping_patience", 3))
        )
        self.trainer.add_callback(early_stopping)
        self.model.config.use_cache = False

        if not getattr(self, "skip_training", False):
            self.trainer.train()

    def load_ft_model(self, checkpoint_path: str = None) -> None:
        """
        Load a PEFT LoRA checkpoint on top of the base model.

        Parameters
        ----------
        checkpoint_path : str, optional
            Path to the saved PEFT adapter checkpoint. Falls back to
            `self.checkpoint_path` if not provided.
        """
        path = checkpoint_path or getattr(self, "checkpoint_path", None)
        if path is None:
            raise ValueError("No checkpoint_path provided or set on model instance.")
        self.model = PeftModel.from_pretrained(self.model, path)
        print(f"Loaded fine-tuned LoRA adapter from {path}")

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load a LoRA checkpoint adapter onto the current model.

        Parameters
        ----------
        checkpoint_path : str
            Directory containing the saved PEFT adapter.
        """
        self.model = PeftModel.from_pretrained(self.model, checkpoint_path)

    def invoke_extsum_abssum(self, dialogue: str) -> str:
        """
        Run greedy inference to generate a joint extractive+abstractive summary.

        Formats the dialogue with the configured prompt template, tokenizes
        to max_length, and decodes the model output. The extractive and
        abstractive sections are separated by two newlines in the output.

        Parameters
        ----------
        dialogue : str
            Newline-separated customer support dialogue.

        Returns
        -------
        str
            Model output after the prompt ending, containing both summary sections.
        """
        eval_prompt = (
            self.extractive_abstractive_prompt
            + " \n\n"
            + dialogue
            + "\n\n"
            + self.prompt_ending
        )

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
            decoded_output = self.eval_tokenizer.batch_decode(
                output,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

        try:
            result = decoded_output[0].split(self.prompt_ending)[-1].strip()
        except (IndexError, AttributeError):
            result = decoded_output[0].strip()

        return result
