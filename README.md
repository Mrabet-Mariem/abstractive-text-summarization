# Abstractive Text Summarization Using Deep Learning and Transformer Models

A solo NLP project that fine-tunes the pretrained **T5-small** Transformer to generate abstractive summaries of news articles. The project compares full fine-tuning with Low-Rank Adaptation (LoRA), evaluates performance with ROUGE, and includes five-fold cross-validation and a qualitative review of generated summaries.

## Project contents

- `notebooks/abstractive-text-summarization.ipynb` — main implementation notebook.
- `results/cross_validation_results.csv` — results for the five cross-validation folds.
- `results/cross_validation_summary.csv` — mean and standard deviation across folds.
- `results/final_test_scores.csv` — final test metrics.

## Model and dataset

- Base model: [`google-t5/t5-small`](https://huggingface.co/google-t5/t5-small)
- Dataset: **News Articles and Summary** ([Kaggle dataset](https://www.kaggle.com/datasets/endofnight17j03/news-articles-and-summary))
- Input field: `article`
- Reference summary field: `highlights`
- Input length: 512 tokens
- Target length: 128 tokens
- Task prefix: `summarize: `

## Experiments

The notebook includes a pretrained baseline, two full fine-tuning experiments, LoRA fine-tuning, five-fold cross-validation, and final test evaluation.

### Main model comparison

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|---|---:|---:|---:|---:|
| Pretrained T5-small baseline | 0.3736 | 0.1550 | 0.2636 | 0.3220 |
| Full fine-tuning (5K, 1 epoch) | 0.3691 | 0.1488 | 0.2580 | 0.3162 |
| Full fine-tuning (10K, 2 epochs) | 0.3818 | 0.1609 | 0.2695 | 0.3267 |
| LoRA (10K, 2 epochs) | 0.3747 | 0.1533 | 0.2619 | 0.3212 |

The LoRA experiment updates 294,912 of 60,801,536 parameters (approximately 0.485%).

### Five-fold cross-validation

The five-fold experiment uses a reproducible 10,000-example subset. Each fold trains on 8,000 examples and validates on 2,000; ROUGE is calculated on 200 examples from each validation fold.

| Metric | Mean | Standard deviation |
|---|---:|---:|
| Validation loss | 3.7481 | 0.0332 |
| ROUGE-1 | 0.3673 | 0.0055 |
| ROUGE-2 | 0.1679 | 0.0057 |
| ROUGE-L | 0.2650 | 0.0068 |
| ROUGE-Lsum | 0.3197 | 0.0060 |

### Final test evaluation

The selected full fine-tuned model was evaluated on a reproducible random sample of **2,000 examples** from the 11,490-example test set (not the complete test set).

| Metric | Score |
|---|---:|
| ROUGE-1 | 0.4041 |
| ROUGE-2 | 0.1846 |
| ROUGE-L | 0.2846 |
| ROUGE-Lsum | 0.3478 |

The test and validation results should not be compared as if they were produced under identical settings: the final test evaluation used two beams, while cross-validation generation used four beams.

## Running the notebook

The notebook was developed in a Kaggle notebook environment with a Tesla T4 GPU. It uses Python, PyTorch, Hugging Face Transformers, Datasets, Evaluate, and PEFT.

1. Open the notebook in Kaggle.
2. Make the three dataset CSV files available to the notebook. The expected columns are `article` and `highlights` (an `id` column may also be present).
3. Check the dataset paths in the configuration cells. The notebook currently uses Kaggle-style paths under `/kaggle/working/data`.
4. Run the notebook cells in order. Training and generation can take substantial time and require a GPU for practical execution.

The notebook's data-download cell uses Google Drive file IDs configured in the notebook. If those files are not accessible, upload or attach the CSV files yourself and update the paths. Do not commit the dataset CSV files or trained model weights to this repository.

## Limitations

- Training experiments use subsets of the available training data rather than the entire cleaned training set.
- The five-fold ROUGE calculation uses 200 examples per fold, although validation loss is calculated on each complete validation fold.
- Final test metrics are based on 2,000 randomly selected examples, not all 11,490 test examples.
- ROUGE measures overlap with reference summaries and does not guarantee factual correctness, completeness, or readability.
- Qualitative inspection found examples of information omission, repetition, and factual inaccuracies.
- Articles are truncated to 512 input tokens, so information later in longer articles may be missed.

## Reproducibility and files not included

The repository contains the notebook and compact result tables. It does not include the full dataset, trained model checkpoint, generated predictions file, or Turnitin submission receipt. The Turnitin receipt is a private academic record and should not be published.

## Author

Mariem Mrabet  
Haliç University
