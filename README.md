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
5. Compare DistilBERT performance against a TF-IDF + Logistic Regression baseline.
6. Measure model training and inference times.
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
|       +-- model.safetensors  (download separately from Hugging Face)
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
|   +-- 01_api_home.png
|   +-- 02_api_endpoints.png
|   +-- 03_api_prediction.png
|   +-- 04_empty_text_validation.png
|   +-- 05_test_sports.png
|   +-- 06_test_medical.png
|   +-- 07_test_politics.png
|   +-- 08_comparison_table.png
|   +-- api_prediction_computer_graphics.png
|   +-- api_prediction_medical.png
|   +-- api_prediction_politics.png
|   +-- api_prediction_sports.png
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
Note: `model.safetensors` is not stored in GitHub; it must be downloaded from the Hugging Face model repository before running the API.

## Quick Start: Setup and Run Every Project File (Windows PowerShell)

Run the commands below from the **project root folder** (the folder that contains `requirements.txt`, `src/`, `app/`, and `notebooks/`). The commands use the module form (`python -m ...`) so Python uses the active virtual environment.

### A. Clone the repository and install dependencies

```powershell
# Clone the GitHub repository
git clone https://github.com/kalyanasundar66/Week-3-Assessment-Task-4-Transformers_Fine_Tuning_and_Serving.git

# Move into the project folder
cd Week-3-Assessment-Task-4-Transformers_Fine_Tuning_and_Serving

# Create and activate the virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Upgrade pip and install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, run this once in the same PowerShell window and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### B. Download the fine-tuned model

The large model weights are hosted on Hugging Face, not in the GitHub repository. Download them before running the fine-tuned model test, CPU benchmark, model comparison, or API.

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='kalyanasundar/distilbert-week3-task4', local_dir='models/distilbert_finetuned')"
```

Check that this file exists after downloading:

```powershell
Test-Path .\models\distilbert_finetuned\model.safetensors
```

The command should return `True`.

### C. Run each Python script by its filename

Run these commands from the project root, with `.venv` activated.

| File name | Command | What it runs / creates |
|---|---|---|
| `src/tokenizer_demo.py` | `python -m src.tokenizer_demo` | Demonstrates DistilBERT tokens, input IDs, attention masks, and batch shapes. |
| `src/pipeline_demo.py` | `python -m src.pipeline_demo` | Runs the sentiment-analysis and named entity recognition pipelines. |
| `src/baseline_and_timing.py` | `python -m src.baseline_and_timing` | Runs the standalone TF-IDF + Logistic Regression baseline and writes `results/tfidf_metrics.json`. This script uses its own stratified 80/20 split. |
| `src/test_finetuned_model.py` | `python -m src.test_finetuned_model` | Loads the downloaded fine-tuned DistilBERT model and runs sample predictions. |
| `src/benchmark_cpu.py` | `python -m src.benchmark_cpu` | Measures CPU inference for TF-IDF and DistilBERT on the controlled test split; writes `results/cpu_benchmark_metrics.json`. |
| `src/compare_models.py` | `python -m src.compare_models` | Creates the model comparison metrics, CSV table, and comparison visualizations under `results/`. Run after the CPU benchmark. |

**Recommended execution order:**

```powershell
python -m src.tokenizer_demo
python -m src.pipeline_demo
python -m src.baseline_and_timing
python -m src.test_finetuned_model
python -m src.benchmark_cpu
python -m src.compare_models
```

The tokenizer and pipeline demonstrations use pretrained Hugging Face models and may download model files the first time they run. The fine-tuned model test, benchmark, and comparison require the model download in section B. Benchmark timings can vary with CPU load and hardware.

### D. Run the fine-tuning notebook (Google Colab)

Notebook:
`notebooks/Task4_DistilBERT_Fine_Tuning.ipynb`

1. Open Google Colab.
2. Upload `Task4_DistilBERT_Fine_Tuning.ipynb`.
3. Upload `data/text_dataset.csv` to the Colab `/content` directory.
4. Select Runtime > Change runtime type > T4 GPU.
5. Run all notebook cells from top to bottom.

The notebook trains DistilBERT for 3 epochs using the Hugging Face Trainer API.
It selects the best checkpoint using validation macro F1 and reserves
the test dataset for final evaluation.

After training, the notebook saves the fine-tuned model and tokenizer
in `/content/distilbert_finetuned/` and provides a ZIP download.

The notebook saves its training summary as `/content/distilbert_metrics.json` in Colab. Download that file and place it in the project `results/` folder as `results/distilbert_metrics.json` to keep the repository's training metrics synchronized.

### E. Start the FastAPI application (`app/api.py`)

Make sure the model has been downloaded into `models/distilbert_finetuned/`. Start the API from the project root:

```powershell
python -m uvicorn app.api:app --reload
```

Keep this PowerShell window open while using the API. Open these URLs in a browser:

- API home: http://127.0.0.1:8000/
- Swagger interactive documentation: http://127.0.0.1:8000/docs

To stop the API, press `Ctrl + C` in the PowerShell window running Uvicorn.

### F. Test the API from a second PowerShell window

Activate the same virtual environment in the second window if needed, then send a prediction request:

```powershell
$body = @{
    text = "Computer graphics is used to create images, animations and visual effects."
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

The response contains the input text, predicted category, and confidence score. The predicted category should be one of `comp.graphics`, `rec.sport.baseball`, `sci.med`, or `talk.politics.misc`.

Test whitespace-only input validation:

```powershell
try {
    Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body '{"text":"   "}'
} catch {
    $_.Exception.Response.StatusCode
    $_.ErrorDetails.Message
}
```

Expected result: HTTP `422 Unprocessable Entity` with the message `Text cannot be empty.`

### G. Which files are run directly?

- **Run as Python modules:** the six files inside `src/` listed in section C.
- **Run as a notebook:** `notebooks/Task4_DistilBERT_Fine_Tuning.ipynb` using Google Colab, as it expects the Colab `/content` directory and `google.colab` utilities.
- **Run through Uvicorn:** `app/api.py` using `python -m uvicorn app.api:app --reload`. Do not start it by double-clicking the file.
- **Input data:** `data/text_dataset.csv` is read by the notebook/scripts; it is not a program to execute.
- **Dependencies/configuration:** `requirements.txt` is installed with pip; `.gitignore` is used by Git; neither is run as a Python program.
- **Generated outputs:** JSON, CSV, PNG, TXT, model, and screenshot files under `results/`, `models/`, and `screenshots/` are outputs or supporting assets, not scripts to execute.

---


## 1. Dataset

The project uses a labelled text dataset derived from the 20 Newsgroups dataset.

The dataset contains four categories for multi-class text classification.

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

### Class Distribution

| Class | Description |
|---|---|
| `comp.graphics` | Computer graphics and image processing |
| `rec.sport.baseball` | Baseball and sports discussions |
| `sci.med` | Medical and healthcare discussions |
| `talk.politics.misc` | Political discussions |

A stratified 70/10/20 split was used: 70% for training, 10% for validation and 20% for final testing. **No test-set leakage was used for checkpoint selection:** the notebook configures the Trainer with `eval_dataset=val_dataset`, `load_best_model_at_end=True` and `metric_for_best_model="macro_f1"`. The test dataset is only used after training through `trainer.predict(test_dataset)` for the final evaluation. Therefore, the existing split and trained checkpoint do not require retraining to correct the reviewer's test-set-selection concern.

## 2. DistilBERT Tokenizer Demonstration

The pretrained tokenizer `distilbert-base-uncased` converts text into numerical representations that can be processed by the Transformer model.

Two example sentences were used:

1. Transformers are powerful models for natural language processing.
2. I am learning how to fine-tune DistilBERT for text classification.

The tokenizer demonstrates:

- **Tokens:** Text pieces generated by the tokenizer.
- **Input IDs:** Numerical IDs representing the tokens.
- **Attention Mask:** Identifies actual input tokens and padding tokens.

### Actual Tokenizer Output

The following is the console output from the tokenizer demonstration:

```text
=================================================================
DISTILBERT TOKENIZER DEMONSTRATION
=================================================================

Loading DistilBERT tokenizer...
Tokenizer loaded successfully!

TOKENIZER OUTPUT
-----------------------------------------------------------------

Sentence 1:
Transformers are powerful models for natural language processing.

Tokens:
['[CLS]', 'transformers', 'are', 'powerful', 'models', 'for', 'natural', 'language', 'processing', '.', '[SEP]', '[PAD]', '[PAD]', '[PAD]', '[PAD]', '[PAD]', '[PAD]']

Input IDs:
[101, 19081, 2024, 3928, 4275, 2005, 3019, 2653, 6364, 1012, 102, 0, 0, 0, 0, 0, 0]

Attention Mask:
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

Sentence 2:
I am learning how to fine-tune DistilBERT for text classification.

Tokens:
['[CLS]', 'i', 'am', 'learning', 'how', 'to', 'fine', '-', 'tune', 'di', '##sti', '##lbert', 'for', 'text', 'classification', '.', '[SEP]']

Input IDs:
[101, 1045, 2572, 4083, 2129, 2000, 2986, 1011, 8694, 4487, 16643, 23373, 2005, 3793, 5579, 1012, 102]

Attention Mask:
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

BATCH INFORMATION
-----------------------------------------------------------------
Input IDs Shape: torch.Size([2, 17])
Attention Mask Shape: torch.Size([2, 17])

Tokenizer demonstration completed!
```

### Run the tokenizer demonstration

```powershell
python -m src.tokenizer_demo
```

## 3. Hugging Face Pipeline Demonstrations

### 3.1 Sentiment Analysis

The sentiment-analysis pipeline classifies text into positive or negative sentiment.

Three example sentences were evaluated:

1. I really enjoyed learning about transformers and NLP.
2. The movie was boring and I did not like it.
3. The new technology is amazing and very useful.

The pipeline returns a sentiment label and confidence score. In the latest local run, all three sentiment predictions completed successfully.

### 3.2 Named Entity Recognition

The NER pipeline identifies named entities in text, including people, organizations and locations.

Three example sentences were evaluated:

1. Sundar works at Google in California.
2. Barack Obama visited Microsoft in Seattle.
3. Microsoft was founded by Bill Gates and Paul Allen.

### Actual Hugging Face Pipeline Output

The following is the console output from the sentiment-analysis and NER demonstrations:

```text
=================================================================
HUGGING FACE PIPELINE DEMONSTRATION
=================================================================

=================================================================
SENTIMENT ANALYSIS PIPELINE
=================================================================

Loading sentiment analysis model...
Sentiment model loaded successfully!

SENTIMENT RESULTS
-----------------------------------------------------------------

Sentence: I really enjoyed learning about transformers and NLP.
Predicted Sentiment: POSITIVE
Confidence: 0.9997

Sentence: The movie was boring and I did not like it.
Predicted Sentiment: NEGATIVE
Confidence: 0.9995

Sentence: The new technology is amazing and very useful.
Predicted Sentiment: POSITIVE
Confidence: 0.9999

=================================================================
NAMED ENTITY RECOGNITION (NER) PIPELINE
=================================================================

Loading NER model...
NER model loaded successfully!

NER RESULTS
-----------------------------------------------------------------

Sentence: Sundar works at Google in California.
Entity: Sundar | Type: PER | Confidence: 0.9821
Entity: Google | Type: ORG | Confidence: 0.9986
Entity: California | Type: LOC | Confidence: 0.9996

Sentence: Barack Obama visited Microsoft in Seattle.
Entity: Barack Obama | Type: PER | Confidence: 0.9995
Entity: Microsoft | Type: ORG | Confidence: 0.9986
Entity: Seattle | Type: LOC | Confidence: 0.9991

Sentence: Microsoft was founded by Bill Gates and Paul Allen.
Entity: Microsoft | Type: ORG | Confidence: 0.9984
Entity: Bill Gates | Type: PER | Confidence: 0.9995
Entity: Paul Allen | Type: PER | Confidence: 0.9997

=================================================================
ALL PIPELINE DEMONSTRATIONS COMPLETED!
=================================================================
```

**Runtime note:** The NER checkpoint emitted a non-blocking message that BERT pooler weights were unused when initializing the token-classification model. The NER model loaded successfully and returned the expected entities.

### Run both pipeline demonstrations

```powershell
python -m src.pipeline_demo
```

## 4. DistilBERT Fine-Tuning

The pretrained model used for this project is:

`distilbert-base-uncased`

The model was fine-tuned for four-class sequence classification using the Hugging Face Trainer API.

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

The best model was selected using validation macro F1-score. The test set was kept separate and used only for final evaluation.

### Training Results

| Metric | Result |
|---|---:|
| Training loss | 0.2901 |
| Test accuracy | 91.63% |
| Test macro F1-score | 91.37% |
| Validation accuracy | 92.92% |
| Validation macro F1-score | 92.62% |

### Classification Report

The following classification report was obtained from the held-out test dataset:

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

The directory contains:

- `config.json`
- `label_mapping.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `training_args.bin` (if included in the downloaded artifact)
- `model.safetensors` (downloaded from Hugging Face Hub)

The large `model.safetensors` file is hosted separately on Hugging Face Hub and must be downloaded before running the API.

The model can be loaded locally for evaluation and API inference without repeating the training process.

## Download the Fine-Tuned Model

The fine-tuned DistilBERT model is hosted on Hugging Face Hub because the model weights exceed GitHub's individual file size limit.

**Hugging Face Model Repository:**

https://huggingface.co/kalyanasundar/distilbert-week3-task4

### Setup and Download Instructions

After cloning the GitHub repository, open PowerShell in the project directory and create a virtual environment:

```powershell
python -m venv .venv
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```powershell
pip install -r requirements.txt
```

Download the fine-tuned model into the expected directory:

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='kalyanasundar/distilbert-week3-task4', local_dir='models/distilbert_finetuned')"
```

The downloaded model weights will be saved in:

```text
models/distilbert_finetuned/
```

After the download completes, start the FastAPI application:

```powershell
python -m uvicorn app.api:app --reload
```

Open the API documentation:

http://127.0.0.1:8000/docs

**One-line model hosting note:** `model.safetensors` is hosted on the public Hugging Face model repository and is not committed to GitHub; run the `snapshot_download` command above before starting the API.

## 5. TF-IDF Baseline

A traditional machine learning baseline was implemented using:

- TF-IDF vectorization
- Logistic Regression classification
- Maximum features: 20,000
- N-gram range: (1, 2)
- Minimum document frequency: 2
- Sublinear TF enabled
- Maximum iterations: 1,000
- Balanced class weights

The standalone script `src/baseline_and_timing.py` uses a separate stratified 80/20 split and writes `results/tfidf_metrics.json`. Those standalone metrics are not used for the controlled comparison below. For the controlled comparison, the benchmark script trains TF-IDF on the same 2,465 training samples used by the DistilBERT training split and evaluates it on the same held-out test set of 705 samples.

## 6. TF-IDF vs Fine-Tuned DistilBERT Comparison

Both models were evaluated on the same 705 held-out test samples. The CPU inference benchmark was run on the same local Intel CPU for both models. The figures below reflect the latest completed local benchmark run; timings can vary slightly between runs.

### Final Comparison Table

| Evaluation Metric | TF-IDF + Logistic Regression | Fine-tuned DistilBERT |
|---|---:|---:|
| Accuracy | 83.97% | **91.63%** |
| Macro F1-score | 83.72% | **91.37%** |
| Total inference time (seconds; all 705 test samples) | 0.7870 sec | 34.9471 sec |
| Average inference time (milliseconds per sample) | 1.1163 ms/sample | 49.5703 ms/sample |
| Training time | 0.6680 sec (CPU) | 53.63 sec (Tesla T4 GPU; not directly comparable) |

### CPU Benchmark Methodology

- Hardware: Intel CPU (Intel64 Family 6 Model 142 Stepping 12).
- Device used for both inference benchmarks: CPU.
- Evaluation set: the same 705 held-out test samples.
- Total inference time is the elapsed time for all 705 test samples; per-sample time is the total divided by 705 and is reported in milliseconds per sample.
- Latest local run: TF-IDF training 0.668027 seconds, inference 0.787006 seconds (1.1163 ms/sample); DistilBERT training 53.63 seconds on an NVIDIA Tesla T4 GPU and inference 34.947094 seconds (49.5703 ms/sample) on the local CPU.
- Both models were evaluated using the same dataset split and label targets.
- Inference timing excludes five warm-up runs and measures per-sample prediction.
- DistilBERT training was performed separately on an NVIDIA Tesla T4 GPU. Its GPU training time is shown for reference only and is not a controlled comparison with TF-IDF CPU training time.
- GPU inference time is not reported because no comparable GPU inference run was captured for this benchmark. The reported inference comparison is CPU-only; no GPU latency is estimated.

### Performance Analysis

- DistilBERT achieved 91.63% test accuracy, compared with 83.97% for TF-IDF.
- DistilBERT achieved a test macro F1-score of 91.37%, compared with 83.72% for TF-IDF.
- DistilBERT improved accuracy by 7.66 percentage points and macro F1-score by 7.65 percentage points.
- TF-IDF inference was faster on the tested CPU: 1.1163 ms per sample, compared with 49.5703 ms per sample for DistilBERT.
- These results illustrate the trade-off: DistilBERT achieved stronger classification performance, while TF-IDF required less CPU inference time.

### Generated Comparison Files

The benchmark and comparison scripts generate the following files:

| File | Description |
|---|---|
| `cpu_benchmark_metrics.json` | Metrics from the same-CPU benchmark |
| `comparison_metrics.json` | Structured model comparison metrics |
| `comparison_table.csv` | Model comparison data |
| `comparison_table.png` | Comparison table image |
| `comparison_chart.png` | Accuracy and macro F1 bar chart |

Run the CPU benchmark and generate the comparison outputs:

```powershell
python -m src.benchmark_cpu
python -m src.compare_models
```

**Evaluation protocol:** The fine-tuning notebook uses separate training, validation and test sets. The validation set is used for checkpoint selection, and the held-out test set is reserved for final evaluation. The controlled baseline comparison uses the same training and test partitions. The earlier timing pair measured under different setups is not used in this comparison.

## 7. FastAPI Model Serving

A FastAPI application is implemented in:

```text
app/api.py
```

The application loads the fine-tuned DistilBERT tokenizer and model when the API starts. The loaded model is reused for subsequent prediction requests.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API home and health response |
| POST | `/predict` | Predicts the text category |

### Start the API

If you have not already set up the project, create and activate a virtual environment and install the dependencies:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

Make sure you have downloaded the fine-tuned model using the instructions in **Download the Fine-Tuned Model**.

Start the API:

```powershell
python -m uvicorn app.api:app --reload
```

Open the Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

### Example Prediction Request

```json
{
  "text": "Computer graphics is used to create images, animations and visual effects."
}
```

### Actual Successful Response

The following response is transcribed from the successful `/predict` request shown in `screenshots/03_api_prediction.png`:

```json
{
  "text": "Computer graphics is used to create images, animations and visual effects.",
  "label": "comp.graphics",
  "confidence": 0.9824
}
```

The confidence value `0.9824` is the actual value displayed in the captured API response for this input. Confidence can vary for different input text.

### Empty Text Validation

An empty or whitespace-only text request is rejected with HTTP status code `422 Unprocessable Entity`. The request model uses `min_length=1` for empty strings, and the endpoint additionally applies `strip()` followed by an explicit empty-value check. This second check is what rejects a value such as `"   "` before tokenization or inference.

To test whitespace-only input in PowerShell while the API is running:

```powershell
try {
    Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body '{"text":"   "}'
} catch {
    $_.Exception.Response.StatusCode
    $_.ErrorDetails.Message
}
```

The expected status is `422 Unprocessable Entity`.

## 8. Testing the Fine-Tuned Model

The saved model can be tested independently of the API.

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
5. For this project, DistilBERT was selected because the primary objective is multi-class text classification rather than text generation.

## 10. Screenshots

The `screenshots/` directory contains evidence of the completed implementation.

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
| `api_prediction_computer_graphics.png` | Successful computer graphics category prediction |
| `api_prediction_medical.png` | Successful medical category prediction |
| `api_prediction_politics.png` | Successful politics category prediction |
| `api_prediction_sports.png` | Successful sports category prediction |

## 11. Concepts Practiced

- Transformer architecture
- DistilBERT tokenizer
- Input IDs and attention masks
- Hugging Face pipelines
- Sentiment analysis
- Named Entity Recognition
- Fine-tuning pretrained Transformer models
- Hugging Face Trainer API
- Multi-class text classification
- Accuracy and macro F1-score
- Classification reports
- TF-IDF and Logistic Regression
- Transformer versus traditional ML comparison
- Training and inference time measurement
- FastAPI model deployment
- Pydantic request validation
- REST API prediction and confidence scores

## 12. Conclusion

This project demonstrates a complete NLP workflow using Hugging Face Transformers, from text preprocessing and tokenization to model fine-tuning, evaluation and API deployment.

The fine-tuned DistilBERT model achieved **91.63% test accuracy and a 91.37% test macro F1-score**, outperforming the controlled TF-IDF + Logistic Regression baseline, which achieved 83.97% accuracy and 83.72% macro F1-score on the same 705 test samples.

The same-CPU benchmark also showed that TF-IDF had lower inference latency on the tested machine, while DistilBERT provided stronger classification performance. DistilBERT training was performed on an NVIDIA Tesla T4 GPU, so its training time is not directly compared with the TF-IDF CPU training time.

Finally, the fine-tuned model was integrated with FastAPI to provide text classification predictions through a REST API, including confidence scores and input validation.

**Project Status: Completed**
