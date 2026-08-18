# ATML Assignment 0: Exploring Deep Learning Fundamentals

This repository contains the implementation and analysis of foundational deep learning paradigms for the Advanced Topics in Machine Learning (CS6304) course. 

## Project Overview
The experiments in this repository cover three distinct areas of modern representation learning and generative modeling:
1. **Vision Transformers (ViT):** Linear probing evaluation comparing `[CLS]` token representations versus mean-pooling on CIFAR-10.
2. **Vision-Language Models (CLIP):** Zero-shot classification on STL-10, visualization of the cross-modal modality gap, and alignment of embedding spaces using the orthogonal Procrustes transform.
3. **Variational Autoencoders (VAE):** Implementation of an MLP-based VAE from scratch to model the MNIST dataset, including latent space visualization and synthetic digit generation.

## Repository Structure
* `notebooks/`: Contains the Jupyter notebooks for all tasks, including exploratory data analysis, PyTorch training loops, and Matplotlib visual evaluations.
* `metrics/`: Saved PyTorch tensor files (`.pt`) containing baseline metrics and evaluation results to prevent the need for full retraining.
* `requirements.txt`: The frozen Python dependencies required to reproduce the environment.

## Reproducibility and Setup
This codebase was developed and accelerated locally using an Nvidia RTX GPU. To replicate the environment and run the notebooks:

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt