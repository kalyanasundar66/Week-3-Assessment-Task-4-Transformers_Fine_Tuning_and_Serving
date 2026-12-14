# Week 3 - Task 4: Transformers - Fine-Tuning and Serving

## Project Overview

This project demonstrates an end-to-end Natural Language Processing (NLP) workflow using Hugging Face Transformers.

The project covers DistilBERT tokenization, pretrained NLP pipelines, fine-tuning a DistilBERT model for multi-class text classification, evaluating model performance, comparing Transformer-based classification with a traditional TF-IDF baseline, and deploying the fine-tuned model using FastAPI.

The application classifies text into one of four categories:

- `comp.graphics`
- `rec.sport.baseball`
- `sci.med`
- `talk.politics.misc`

## Objectives

1. Demonstrate DistilBERT tokenization using two sentences.
2. Run sentiment-analysis and named entity recognition (NER) pipelines on three sentences each.
3. Fine-tune `distilbert-base-uncased` using the Hugging Face Trainer API.
4. Evaluate the fine-tuned model using accuracy and macro F1-score.
5. Compare Transformer-based classification with a traditional TF-IDF baseline.
6. Measure model inference time under controlled CPU conditions.
7. Generate comparison metrics, CSV results, and visualizations.
8. Deploy the fine-tuned model using FastAPI.
9. Validate successful predictions and empty-text requests.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Tokenization, pipelines and pretrained models |
| DistilBERT | Transformer classification model |
| Hugging Face Trainer | Model fine-tuning |
| Scikit-learn | TF-IDF baseline and evaluation |
| Pandas | Dataset processing and comparison tables |
| Matplotlib | Result visualization |
| FastAPI | Model serving |
| Uvicorn | API server |
| Pydantic | Request validation |

## Project Structure

```text
Week-3-Assessment-Task-4-Transformers_Fine_Tuning_and_Serving/
|
+-- app/
|   +-- api.py
|
+-- data/
|   +-- text_dataset.csv
|
+-- models/
|   +-- distilbert_finetuned/
|       +-- config.json
|       +-- label_mapping.json
|       +-- tokenizer.json
|       +-- tokenizer_config.json
|       +-- training_args.bin
|       +-- model.safetensors (download from Hugging Face)
|
+-- notebooks/
|   +-- Task4_DistilBERT_Fine_Tuning.ipynb
|
+-- results/
|   +-- cpu_benchmark_metrics.json
|   +-- comparison_metrics.json
|   +-- comparison_table.csv
|   +-- comparison_table.png
|   +-- comparison_chart.png
|   +-- distilbert_metrics.json
|   +-- tfidf_metrics.json
|   +-- tokenizer_output.txt
|   +-- pipeline_output.txt
|
+-- screenshots/
|   +-- API and prediction screenshots
|
+-- src/
|   +-- baseline_and_timing.py
|   +-- benchmark_cpu.py
|   +-- compare_models.py
|   +-- pipeline_demo.py
|   +-- test_finetuned_model.py
|   +-- tokenizer_demo.py
|
+-- .gitignore
+-- requirements.txt
+-- README.md
```

**Model weights note:** `model.safetensors` is intentionally hosted on Hugging Face Hub rather than committed to GitHub. Download it using the command below before starting the API.

## 1. Dataset

The project uses a labelled text dataset derived from the 20 Newsgroups dataset. It contains four categories for multi-class text classification.

### Dataset Information

| Description | Value |
|---|---:|
| Total records | 3,523 |
| Number of classes | 4 |
| Training samples | 2,465 |
| Validation samples | 353 |
| Testing samples | 705 |
| Training/validation/testing split | 70/10/20 |
| Random state | 42 |
| Missing values | 0 |

A stratified 70/10/20 split was used: 70% training, 10% validation and 20% testing. **The validation set was used for best-checkpoint selection using macro F1; the test set was reserved for one final evaluation after training.** The notebook's Trainer uses `eval_dataset=val_dataset`, `load_best_model_at_end=True` and `metric_for_best_model="macro_f1"`. Test predictions are generated separately using `trainer.predict(test_dataset)`.

### Class Distribution

| Class | Description |
|---|---|
| `comp.graphics` | Computer graphics and image processing |
| `rec.sport.baseball` | Baseball and sports discussions |
| `sci.med` | Medical and healthcare discussions |
| `talk.politics.misc` | Political discussions |

## 2. DistilBERT Tokenizer Demonstration

The pretrained tokenizer `distilbert-base-uncased` converts text into numerical representations that can be processed by the Transformer model.

Two example sentences were used:

1. Transformers are powerful models for natural language processing.
2. I am learning how to fine-tune DistilBERT for text classification.

The tokenizer demonstrates tokens, input IDs and attention masks.

Run the tokenizer demonstration:

```powershell
python -m src.tokenizer_demo
```

## 3. Hugging Face Pipeline Demonstrations

### 3.1 Sentiment Analysis

The sentiment-analysis pipeline classifies text into positive or negative sentiment. Three example sentences were evaluated:

1. I really enjoyed learning about transformers and NLP.
2. The movie was boring and I did not like it.
3. The new technology is amazing and very useful.

### 3.2 Named Entity Recognition

The NER pipeline identifies named entities such as people, organizations and locations. Three example sentences were evaluated:

1. Sundar works at Google in California.
2. Barack Obama visited Microsoft in Seattle.
3. Microsoft was founded by Bill Gates and Paul Allen.

Run both pipeline demonstrations:

```powershell
python -m src.pipeline_demo
```

The actual console outputs are included in `results/tokenizer_output.txt` and `results/pipeline_output.txt`.

## 4. DistilBERT Fine-Tuning

The pretrained model used is `distilbert-base-uncased`. It was fine-tuned for four-class sequence classification using the Hugging Face Trainer API.

### Training Configuration

| Parameter | Value |
|---|---:|
| Base model | distilbert-base-uncased |
| Number of classes | 4 |
| Epochs | 3 |
| Training batch size | 16 |
| Evaluation batch size | 32 |
| Learning rate | 0.00002 |
| Weight decay | 0.01 |
| Training device | NVIDIA Tesla T4 GPU |
| Training time | 53.63 seconds |

**Checkpoint-selection protocol:** validation macro F1 is the selection metric. The test set is not passed as the Trainer evaluation dataset and does not determine the selected epoch/checkpoint.

### Training Results

| Metric | Result |
|---|---:|
| Training loss | 0.2901 |
| Test accuracy | 91.63% |
| Test macro F1-score | 91.37% |
| Validation accuracy | 92.92% |
| Validation macro F1-score | 92.62% |

### Classification Report

The following classification report was obtained from the final held-out test evaluation:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| comp.graphics | 0.95 | 0.95 | 0.95 | 185 |
| rec.sport.baseball | 0.92 | 0.92 | 0.92 | 186 |
| sci.med | 0.93 | 0.91 | 0.92 | 186 |
| talk.politics.misc | 0.85 | 0.87 | 0.86 | 148 |
| **Macro Average** | **0.91** | **0.91** | **0.91** | **705** |
| **Weighted Average** | **0.92** | **0.92** | **0.92** | **705** |

### Saved Model

The fine-tuned model and tokenizer are saved in:

```text
models/distilbert_finetuned/
```

The folder contains the tokenizer/configuration files and model weights downloaded from Hugging Face Hub. The large `model.safetensors` file is hosted separately and must be downloaded before running the API.

## Download the Fine-Tuned Model

**Hugging Face Model Repository:**  
https://huggingface.co/kalyanasundar/distilbert-week3-task4

The GitHub repository does not include `model.safetensors`; the following command downloads the public model files into the directory expected by the API.

After cloning the repository, open PowerShell in the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='kalyanasundar/distilbert-week3-task4', local_dir='models/distilbert_finetuned')"
```

Then start the FastAPI application:

```powershell
uvicorn app.api:app --reload
```

Open the API documentation at http://127.0.0.1:8000/docs.

**Reviewer note:** The model weights are stored in the public Hugging Face repository, not in GitHub; run the download command above before starting the API.

## 5. TF-IDF Baseline

A traditional machine learning baseline was implemented using TF-IDF vectorization and Logistic Regression.

- Maximum features: 20,000
- N-gram range: (1, 2)
- Minimum document frequency: 2
- Sublinear TF: enabled
- Maximum iterations: 1,000
- Balanced class weights

For the controlled comparison, TF-IDF was trained on the same 2,465 training samples and evaluated on the same 705 test samples used by the DistilBERT split.

## 6. TF-IDF vs Fine-Tuned DistilBERT Comparison

Both models were evaluated on the same 705 held-out test samples. The CPU inference benchmark ran both models on the same local Intel CPU, with single-sample inference and five warm-up samples excluded from timing.

### Final Comparison Table

| Evaluation Metric | TF-IDF + Logistic Regression | Fine-tuned DistilBERT |
|---|---:|---:|
| Accuracy | 83.97% | **91.63%** |
| Macro F1-score | 83.72% | **91.37%** |
| Total inference time (705 samples) | 1.0128 sec | 40.7413 sec |
| Average inference latency | 1.4366 ms/sample | 57.7890 ms/sample |
| Training time | 1.1272 sec (CPU) | 53.63 sec (Tesla T4 GPU; not directly comparable) |

### CPU Benchmark Methodology

- Hardware: Intel CPU (Intel64 Family 6 Model 142 Stepping 12).
- Inference device for both models: CPU.
- Dataset: the identical 705 held-out test samples.
- Five warm-up samples were processed before the timed loop.
- Each test item was timed as a single-sample prediction.
- Per-sample latency is total inference time divided by 705 and converted to milliseconds.
- DistilBERT training was performed separately on an NVIDIA Tesla T4 GPU. Its training time is shown for context only and is not a controlled comparison with TF-IDF CPU training.

DistilBERT GPU inference latency is not reported because a GPU inference benchmark was not recorded in this repository. No GPU timing is estimated or fabricated.

### Performance Analysis

- DistilBERT achieved 91.63% test accuracy, compared with 83.97% for TF-IDF.
- DistilBERT achieved a test macro F1-score of 91.37%, compared with 83.72% for TF-IDF.
- DistilBERT improved accuracy by 7.66 percentage points and macro F1-score by 7.65 percentage points.
- On the tested CPU, TF-IDF required 1.4366 ms per sample, compared with 57.7890 ms per sample for DistilBERT.
- These results show a trade-off: DistilBERT provided stronger classification metrics, while TF-IDF required less CPU inference time.

### Reproduce the Benchmark and Comparison Outputs

```powershell
python -m src.benchmark_cpu
python -m src.compare_models
```

Generated result files include:

| File | Description |
|---|---|
| `cpu_benchmark_metrics.json` | Same-CPU benchmark measurements |
| `comparison_metrics.json` | Structured comparison metrics |
| `comparison_table.csv` | Model comparison data |
| `comparison_table.png` | Comparison table image |
| `comparison_chart.png` | Accuracy and macro F1 chart |

## 7. FastAPI Model Serving

The FastAPI application is implemented in `app/api.py`. It loads the fine-tuned tokenizer and model at startup and reuses them for subsequent prediction requests.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API home and health response |
| POST | `/predict` | Predicts the text category |

Start the API after downloading the model:

```powershell
uvicorn app.api:app --reload
```

Open Swagger documentation:

http://127.0.0.1:8000/docs

### Example Prediction Request

```json
{
  "text": "Computer graphics is used to create images, animations and visual effects."
}
```

### Actual Successful Response

The following response is transcribed from the successful `/predict` request in `screenshots/03_api_prediction.png`:

```json
{
  "text": "Computer graphics is used to create images, animations and visual effects.",
  "label": "comp.graphics",
  "confidence": 0.9824
}
```

The confidence value `0.9824` is the actual captured response for this input; confidence can vary for other input text.

### Empty Text Validation

An empty or whitespace-only text request is rejected with HTTP status code `422 Unprocessable Entity`.

## 8. Testing the Fine-Tuned Model

Run:

```powershell
python -m src.test_finetuned_model
```

The test script loads the saved tokenizer and model, checks the four-class label mapping and generates predictions for example sentences.

## 9. BERT Encoder vs GPT Decoder

1. BERT uses an encoder-only Transformer architecture and processes context from both directions.
2. GPT uses a decoder-only Transformer architecture and predicts the next token autoregressively.
3. BERT is suitable for text understanding tasks such as classification, entity recognition and sentiment analysis.
4. GPT is especially suitable for text generation, conversation and text completion.
5. DistilBERT was selected for this project because the primary objective is multi-class text classification rather than text generation.

## 10. Screenshots

The `screenshots/` directory contains evidence of the API, predictions, input validation and model comparison.

| Screenshot | Description |
|---|---|
| `01_api_home.png` | FastAPI Swagger home page |
| `02_api_endpoints.png` | FastAPI Swagger UI showing GET and POST endpoints |
| `03_api_prediction.png` | Successful prediction request and response |
| `04_empty_text_validation.png` | HTTP 422 validation response |
| `05_test_sports.png` | Sports category prediction |
| `06_test_medical.png` | Medical category prediction |
| `07_test_politics.png` | Politics category prediction |
| `08_comparison_table.png` | TF-IDF and DistilBERT comparison table |
| `api_prediction_computer_graphics.png` | Successful computer graphics prediction |
| `api_prediction_medical.png` | Successful medical prediction |
| `api_prediction_politics.png` | Successful politics prediction |
| `api_prediction_sports.png` | Successful sports prediction |

## 11. Concepts Practiced

- Transformer architecture
- DistilBERT tokenizer, input IDs and attention masks
- Hugging Face pipelines
- Sentiment analysis and Named Entity Recognition
- Fine-tuning pretrained Transformer models
- Hugging Face Trainer API
- Multi-class text classification
- Accuracy, macro F1-score and classification reports
- TF-IDF and Logistic Regression
- Transformer versus traditional ML comparison
- Controlled CPU inference benchmarking
- FastAPI model deployment
- Pydantic request validation
- REST API prediction and confidence scores

## 12. Conclusion

This project demonstrates an end-to-end NLP workflow using Hugging Face Transformers, from tokenization and pretrained pipelines to fine-tuning, evaluation and API deployment.

The fine-tuned DistilBERT model achieved **91.63% test accuracy and 91.37% test macro F1-score**, compared with the controlled TF-IDF baseline results of 83.97% accuracy and 83.72% macro F1-score.

The controlled CPU benchmark reports both total time over the 705 test samples and per-sample latency. The model is served through FastAPI, while its large weights are downloaded from the public Hugging Face repository.

**Project Status: Completed**
