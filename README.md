# MM-CTR — Multimodal Click-Through Rate Prediction

Implementation of the **Multimodal CTR Prediction Challenge (WebConf 2025)** using the **MicroLens_1M_x2** dataset.

This project explores two complementary approaches: learning multimodal item representations (**Task 1**) and predicting user clicks using a custom deep learning architecture (**Task 2**).

**Competition:** https://www.codabench.org/competitions/5372/

## 1. Project Overview

The objective is to predict the probability that a user will click on a recommended item by combining multimodal item information and historical user interactions.

The dataset contains approximately **6.16 million training interactions** and **340,220 validation interactions**.

The project is implemented with **Python, PyTorch, Pandas, NumPy, and Scikit-learn**.

## 2. Project Workflow

| Step | Description |
|---|---|
| 1. Data Exploration | Analyze interactions, click distribution, item features, and user history. |
| 2. Task 2 — CTR Prediction | Develop and train CustomMCTR using provided 128D item embeddings. |
| 3. Fine-Tuning | Continue training with a reduced learning rate to improve ROC-AUC. |
| 4. Evaluation & Submission | Evaluate the best checkpoint and generate test predictions. |
| 5. Task 1 — Multimodal Embeddings | Train a custom fusion encoder to generate new 128D item representations. |
| 6. Task 1 & 2 | Train CustomMCTR using the newly generated embeddings and prepare a combined submission. |


## Model Architectures

### 1. CustomMCTR Multi-Head — Task 2

Our custom CTR prediction model combines a GRU history encoder,
multi-head target attention, gated feature fusion, and an MLP.

![CustomMCTR Multi-Head Architecture](images/custommctr_multihead.png)

### 2. CustomFusionEncoder — Task 1

Our custom multimodal encoder combines text and image features
using trainable projections, learned gated fusion, and
contrastive learning to generate 128-dimensional item embeddings.

![CustomFusionEncoder Architecture](images/custom_fusion_encoder.png)


The resulting embeddings are used as fixed input features for **CustomMCTR**, forming a two-stage Task 1 & 2 pipeline.

## 4. Results

### Task 2 — CustomMCTR

| Model | Validation ROC-AUC | Validation LogLoss |
|---|---:|---:|
| CustomMCTR Multi-Head | 0.743573 | 0.437827 |
| CustomMCTR Multi-Head + Fine-Tuning | **0.744540** | 0.438281 |

Fine-tuning improved validation ROC-AUC using a reduced learning rate of `1e-4`.

### Task 1 & 2 — Combined Pipeline

The combined pipeline generates custom 128D embeddings, trains CustomMCTR, evaluates ROC-AUC and LogLoss, and produces test predictions.

**Combined validation score:** To be reported from the final run.

**Official Codabench leaderboard score:** Not yet verified.

*The reported 0.744540 ROC-AUC is a local validation result for Task 2, not a confirmed official leaderboard score.*

## 5. Project Structure

```text
MM-CTR/
├── data/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_ctr_prediction.ipynb
│   ├── 03_evaluation_submission.ipynb
│   └── 04_task1_custom_pipeline_fixed.ipynb
├── models/
├── outputs/
├── requirements.txt
└── README.md
```

## 6. Evaluation and Submission

The models are evaluated using:

- **ROC-AUC:** Primary performance metric.
- **LogLoss:** Measures prediction quality and confidence.

The final pipeline performs inference on `test_unlabeled.parquet` and generates a submission ZIP containing `prediction.csv` with the columns:

`ID,Task1&2`

No test labels are used during training or inference.

## 7. Conclusion

This project demonstrates the development of custom multimodal representation learning and CTR prediction architectures using PyTorch.

The best validated Task 2 model achieved **0.744540 ROC-AUC**. The combined Task 1 & 2 pipeline extends this work by replacing the provided item embeddings with representations learned through our own multimodal fusion network.