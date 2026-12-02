# PCRC-SFDA

A streamlined training and evaluation pipeline.

## Installation

Install the dependencies listed in [`requirements.txt`](requirements.txt). Install the PyTorch version appropriate for your CUDA environment.

## Code Structure

| File / Directory | Description |
| :--- | :--- |
| [`pre_train.py`](pre_train.py) | Source-domain pretraining |
| [`main_new.py`](main_new.py) | Target-domain adaptation using the full method |
| [`test.py`](test.py) | Quantitative evaluation of a fixed model checkpoint |
| [`project_config.py`](project_config.py) | Shared path configuration |
| [`cmf_dataset.py`](cmf_dataset.py) | Dataset loaders for source training, image-only target adaptation, validation, and testing |
| [`dataset.py`](dataset.py) | Data augmentation used in source-domain training |
| [`Seg_E.py`](Seg_E.py) / [`Seg_D.py`](Seg_D.py) | Encoder and decoder |
| [`res.py`](res.py) | Residual network module |
| [`metrics.py`](metrics.py) | DSC, ASSD, and required helper functions |
| [`train_utils.py`](train_utils.py) | Distance transform for PCG |
| [`param/`](param/) | Existing model and prototype assets with duplicate copies removed |

## Dataset Compatibility

The network in this directory is configured for **AMOS**, with **14 classes (including background)**, a spatial resolution of **240 × 320**, and **three-slice inputs**.

It cannot be used directly with PI-CAI by changing the data path alone.

## Model Checkpoints

| Dataset | Checkpoint | Description |
| :--- | :--- | :--- |
| AMOS | [`best_model3.pth`](param/best_model3.pth) | Best-performing model |
| PI-CAI | [`best_model.pth`](param/best_model.pth) | Best-performing model |
