# Introduction to Machine Learning

**Course:** Supervised Machine Learning: Regression and Classification  
**Topic:** Introduction to Machine Learning

## 1. TL;DR

- Machine Learning (ML) is a subset of Artificial Intelligence that enables computers to learn patterns from data and make predictions without explicitly programming every rule.
- Instead of defining rules manually, we train algorithms using data to build models that can make predictions on unseen examples.

## 2. Key Concepts

**Artificial Intelligence (AI), Machine Learning (ML) and Deep Learning (DL)**

- AI: Broad field of building systems that perform tasks requiring intelligence.
- ML: Subset of AI that learns patterns from data.
- DL: Subset of ML that uses multi-layered neural networks.

**Types of Machine Learning**

| Type | Description | Example |
|---|---|---|
| Supervised Learning | Learns from labelled data. | House price prediction |
| Unsupervised Learning | Identifies patterns in unlabelled data. | Customer segmentation |
| Reinforcement Learning | Learns through rewards and penalties. | Game-playing agent |
| Recommender System | analyzes user behavior and relevant products and service. | Netflix |

**Important Terminology**

| Term | Meaning |
|---|---|
| Dataset | Collection of data used for ML. |
| Training example | One observation in a dataset. |
| Feature (X) | Input variable used for prediction. |
| Target (Y) | Actual output to be predicted. |
| Algorithm | Procedure used to learn patterns. |
| Model | Learned representation produced by training. |
| Training | Learning model parameters from data. |
| Inference | Generating predictions using a trained model. |

**Applications:** Fraud detection, recommendation systems, disease prediction, price forecasting and anomaly detection.

## 3. Maths / Formula

A supervised learning dataset:

$$
\hat{y}^{(i)} = f_{w,b}(x^{(i)}) = wx^{(i)} + b
$$

The model function takes an input $x^{(i)}$ and uses the values of $w$ and $b$ to calculate the predicted output $\hat{y}^{(i)}$.

- $f_{w,b}$: Model function with parameters $w$ and $b$.
- $x^{(i)}$: Input feature of the $i^{th}$ training example.
- $y^{(i)}$: Actual output (target) from the training dataset.
- $\hat{y}^{(i)}$: Predicted output.
- $w$: Weight (slope) that determines the influence of the input.
- $b$: Bias (intercept) that shifts the prediction.
- $i$: Index of the training example, ranging from $1$ to $m$.

**Important:** During training, the algorithm learns suitable values of $w$ and $b$ by using the training data. These learned parameters determine the model's predictions for new inputs.

## 4. Code

Not applicable. This introductory topic focuses on ML fundamentals. Algorithm implementations will be covered in subsequent topics.

## 5. Interview Questions

**Q1. What is the difference between training and inference?**
- Training is the process of learning model parameters from a dataset. Inference is the process of using the trained model to generate predictions for new, unseen inputs.

## 6. Link
https://www.coursera.org/learn/machine-learning/home/module/1
