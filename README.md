# Factual Summarization

Citation-aware factual summarization of customer support dialogues using large language models with PEFT fine-tuning and self-labeling.

## Overview

This project implements **CiteXtral**, a joint extractive and abstractive summarization system built on Mixtral-8x7B-Instruct with LoRA fine-tuning. The system produces structured summaries of customer support dialogues where each abstractive sentence is grounded in extracted dialogue lines and labeled with a semantic tag (ISSUE, RESOLUTION, FEEDBACK, etc.).

The training pipeline uses a self-labeling approach: the model generates pseudo-labels on unlabeled dialogues, an assessment model (Mixtral or GPT-4) scores them using an additive rubric, and only high-confidence examples are used to fine-tune the next cycle.

---

## Key Features

- **HuggingFace Transformers + PEFT/LoRA**: 4-bit quantized Mixtral-8x7B with LoRA adapters (r=8) for memory-efficient fine-tuning
- **Self-labeling pipeline**: Multi-cycle semi-supervised training — generate, assess, filter, fine-tune
- **AWS SageMaker training**: Remote training jobs with S3 data management and CloudWatch metrics
- **Docker containerization**: Multi-service setup with GPU support
- **Kubernetes deployment**: Autoscaling inference service with health probes
- **TypeScript REST API**: Express + Mongoose for request routing and history persistence
- **Svelte + TailwindCSS frontend**: Clean UI for dialogue input and summary display
- **ROUGE evaluation**: Automated evaluation of both extractive and abstractive outputs

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Interface                           │
│              Svelte + TailwindCSS (port 5173)                   │
└───────────────────────┬─────────────────────────────────────────┘
                        │ HTTP
┌───────────────────────▼─────────────────────────────────────────┐
│                   TypeScript REST API                           │
│              Express + Mongoose (port 3000)                     │
│          Routes: POST /api/summarize, GET /api/history          │
└──────────────┬─────────────────────────┬────────────────────────┘
               │ HTTP                    │ Mongoose ODM
┌──────────────▼──────────┐   ┌──────────▼──────────────────────┐
│     Python ML Service   │   │          MongoDB                 │
│   FastAPI + CiteXtral   │   │   Summarization history store    │
│        (port 8000)      │   │          (port 27017)            │
│                         │   └─────────────────────────────────┘
│  ┌───────────────────┐  │
│  │  Mixtral-8x7B     │  │
│  │  + LoRA (PEFT)    │  │
│  │  4-bit quantized  │  │
│  └───────────────────┘  │
└─────────────────────────┘

Training Pipeline:
┌──────────────────────────────────────────────────────────────┐
│                    AWS SageMaker                             │
│  S3 (data) → PyTorch Estimator → CloudWatch (metrics)       │
│                                                              │
│  Self-Labeling Cycles:                                       │
│  Unlabeled Data → CiteXtral inference → Assessment Model     │
│       → Confidence filter → Fine-tune → Next cycle           │
└──────────────────────────────────────────────────────────────┘

Kubernetes (inference):
┌─────────────────────────────────────────┐
│  HPA (1-5 replicas, CPU 70%)           │
│  ┌────────────┐  ┌────────────┐        │
│  │  ML Pod 1  │  │  ML Pod 2  │        │
│  │  GPU: 1    │  │  GPU: 1    │  ...   │
│  └────────────┘  └────────────┘        │
│  ClusterIP Service :8000                │
└─────────────────────────────────────────┘
```

---

## Model: CiteXtral

**CiteXtral** (Citation-aware Mixtral) is a fine-tuned variant of `mistralai/Mixtral-8x7B-Instruct-v0.1` trained for joint extractive + abstractive summarization of customer support dialogues.

**Output format:**
```
Extractive Summary:
1.- Agent: Thank you for contacting support. How can I help?
2.- Customer: My account has been locked for 3 days.
3.- Agent: I can reset that for you right now.

Abstractive Summary with References and Tags:
The customer reported a locked account issue lasting 3 days. {1,2} {ISSUE}
The agent resolved the issue by performing an immediate account reset. {3} {RESOLUTION}
```

**Architecture details:**
| Component | Value |
|---|---|
| Base model | mistralai/Mixtral-8x7B-Instruct-v0.1 |
| Quantization | 4-bit (bitsandbytes, double quant) |
| LoRA rank | r=8, alpha=16 |
| LoRA targets | q_proj, k_proj, v_proj, out_proj, w1, w2, w3, lm_head |
| Optimizer | paged_adamw_8bit |
| Max context | 2000 tokens |

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM backbone | Mixtral-8x7B-Instruct (MistralAI) |
| Fine-tuning | HuggingFace PEFT + LoRA |
| Training framework | HuggingFace Transformers + Accelerate |
| Dataset management | HuggingFace Datasets |
| Evaluation | `evaluate` library (ROUGE-1/2/L) |
| Quantization | bitsandbytes (4-bit NF4) |
| Experiment tracking | Weights & Biases |
| Inference server | FastAPI + uvicorn |
| REST API | TypeScript + Express |
| Database | MongoDB + Mongoose |
| Frontend | SvelteKit + TailwindCSS |
| Containerization | Docker + docker-compose |
| Orchestration | Kubernetes (Deployment, Service, HPA) |
| Cloud training | AWS SageMaker |
| Cloud storage | AWS S3 |
| Cloud monitoring | AWS CloudWatch |
| Python packaging | setuptools / pyproject.toml |

---

## Installation

### Python environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Node.js API

```bash
cd api
npm install
```

### Frontend

```bash
cd frontend
npm install
```

---

## Configuration

Copy and edit the default config:

```bash
cp configs/default.yaml configs/my_run.yaml
```

Key parameters:

```yaml
model_name: citeXtral          # mixtralsumm | citeXtral
dataset_name: tweetsumm        # tweetsumm | tweetsumm++
num_examples_to_train: 301
num_examples_to_evaluate: 110
max_new_tokens: 450
learning_rate: 2e-5
max_steps: 1000
num_cycles: 2                  # self-labeling cycles
confidence_threshold: 0.8      # minimum score to accept a pseudo-label
assessment_model: gpt          # mixtral | gpt
```

---

## Usage

### Training

```bash
python -m factsumm.summarizer \
  --model_name citeXtral \
  --dataset_name tweetsumm \
  --config_file configs/default.yaml
```

### Inference (Python)

```python
from factsumm.models.mixtralsumm import MixtralSumm

model = MixtralSumm()
dialogue = """Agent: Thank you for contacting support, how can I help?
Customer: My order hasn't arrived after 2 weeks.
Agent: I'm sorry to hear that. Let me look into this for you."""

result = model.invoke_extsum_abssum(dialogue)
print(result)
```

### Inference server

```bash
uvicorn factsumm.serve:app --host 0.0.0.0 --port 8000
```

```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"dialogue": "Agent: Hello...\nCustomer: My order..."}'
```

---

## Docker / Kubernetes Deployment

### Docker Compose (all services)

```bash
docker-compose up --build
```

Services:
- Frontend: http://localhost:5173
- API: http://localhost:3000
- ML service: http://localhost:8000
- MongoDB: localhost:27017

### Kubernetes

```bash
kubectl apply -f infra/k8s/deployment.yaml
kubectl apply -f infra/k8s/service.yaml
kubectl apply -f infra/k8s/hpa.yaml
```

Check status:

```bash
kubectl get pods -l app=factual-summarization-ml
kubectl get hpa factual-summarization-hpa
```

---

## AWS SageMaker Training

### Prerequisites

```bash
export AWS_DEFAULT_REGION=us-east-1
export S3_BUCKET=your-bucket-name
export SAGEMAKER_ROLE_ARN=arn:aws:iam::123456789:role/SageMakerRole
```

### Launch training job

```bash
python infra/aws/sagemaker_train.py \
  --config configs/default.yaml \
  --s3-bucket $S3_BUCKET \
  --role $SAGEMAKER_ROLE_ARN
```

### Deploy to SageMaker endpoint

```bash
python infra/aws/sagemaker_deploy.py \
  --model-artifact s3://your-bucket/factual-summ/model.tar.gz \
  --endpoint-name factual-summarization-v1
```

---

## Scripts

```bash
# Local training with Docker GPU
bash scripts/train.sh configs/default.yaml

# Deploy to AWS SageMaker
bash scripts/deploy_aws.sh
```

---

## Evaluation

ROUGE scores are computed automatically after training. Results are saved to `<output_dir>/ave_rouge_scores.txt`:

```
avg_rouge1_extractive: (precision, recall, f1)
avg_rouge2_extractive: (precision, recall, f1)
avg_rougeL_extractive: (precision, recall, f1)
avg_rouge1_abstractive: (precision, recall, f1)
avg_rouge2_abstractive: (precision, recall, f1)
avg_rougeL_abstractive: (precision, recall, f1)
```

---

## Project Structure

```
factual-summarization/
├── factsumm/
│   ├── models/
│   │   ├── backbone.py       # Base class: predict, evaluate, tokenize
│   │   ├── mixtralsumm.py    # Mixtral-8x7B + LoRA training/inference
│   │   └── citeXtral.py      # Self-labeling multi-cycle fine-tuning
│   ├── metrics/
│   │   └── rouge_eval.py     # ROUGE-1/2/L evaluation
│   ├── summarizer.py         # CLI entry point + Summarizer orchestrator
│   ├── serve.py              # FastAPI inference server
│   └── utils.py              # Text processing utilities
├── api/
│   └── src/
│       ├── index.ts           # Express app + MongoDB connection
│       ├── routes/summarize.ts
│       └── models/Summary.ts
├── frontend/
│   └── src/
│       ├── routes/+page.svelte
│       └── lib/components/SummaryCard.svelte
├── infra/
│   ├── aws/
│   │   ├── sagemaker_train.py
│   │   ├── sagemaker_deploy.py
│   │   └── cloudwatch_logger.py
│   └── k8s/
│       ├── deployment.yaml
│       ├── service.yaml
│       └── hpa.yaml
├── configs/
│   └── default.yaml
├── scripts/
│   ├── train.sh
│   └── deploy_aws.sh
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

---

## License

Apache 2.0
