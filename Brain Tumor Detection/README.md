# Explainable Brain Tumour MRI Classification

**Independent computer vision project | Sayan Debnath**

An educational deep learning experiment that uses an ImageNet-pretrained ResNet-18 to classify brain MRI images and Grad-CAM to examine which image regions influence its predictions.

> Research and learning only. This project does not diagnose patients, detect symptoms, or establish tumor boundaries.

## Research objective

Investigate how effectively transfer learning distinguishes four MRI image categories and examine model errors and visual explanations on held-out images.

## Dataset

The [Brain Tumour MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) provides Training and Testing directories with four classes: glioma, meningioma, pituitary and no tumor (`notumor`). The notebook measures actual image counts locally. Download and extract the dataset separately; it is not included in this repository.

## Methodology

1. Audit images and remove exact grayscale pixel duplicates within splits and overlapping test images. Stop on conflicting duplicate labels.
2. Create a stratified 80/20 training/validation split from the cleaned Training directory; retain the cleaned Testing directory for final evaluation.
3. Resize images to 224 × 224, convert to three channels and apply ImageNet normalisation. Apply mild random rotation to training images only.
4. Freeze the pretrained ResNet-18 backbone and train its replacement classification layer using Adam and cross-entropy loss.
5. Select the best checkpoint using validation macro F1. Optionally fine-tune the last residual block with a smaller learning rate.
6. Evaluate held-out image-level accuracy, balanced accuracy, precision, recall, F1, multiclass ROC-AUC and confusion matrix.
7. Generate Grad-CAM overlays for correct and incorrect predictions and export the selected model.

## Technology stack

Python, PyTorch, Torchvision, NumPy, Pandas, scikit-learn, Pillow, Matplotlib, Grad-CAM and JupyterLab.

## Project structure

```text
Brain Tumour MRI/
├── Brain_Tumor_MRI.ipynb
├── requirements.txt
├── README.md
├── .gitignore
├── Training/                 # Download separately
├── Testing/                  # Download separately
├── venv/                     # Local environment
└── outputs/                  # Generated locally
```

## Getting started (Windows CMD)

Open CMD in the project directory. If you do not already have a virtual environment, create one using a Python version supported by PyTorch (Python 3.12 is a reasonable choice).

```cmd
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name brain-mri --display-name "Python (Brain MRI)"
python -m jupyterlab
```

Open `Brain_Tumor_MRI.ipynb`, select **Python (Brain MRI)** and run cells in order. Internet access is required for the first download of pretrained weights. The notebook automatically uses CUDA if available, otherwise CPU. For CUDA-specific installation, consult the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Experiment configuration

| Setting | Default |
|---|---|
| Architecture | ResNet-18 |
| Image size | 224 × 224 |
| Batch size | 16 CPU / 32 CUDA |
| Epochs | 5 |
| Learning rate | 0.001 |
| Validation fraction | 20% |
| Random seed | 42 |
| Optional fine-tuning | Disabled |

Set `QUICK_RUN = True` for a small one-epoch smoke test. Set it back to `False` and restart the kernel before a full experiment. Enable `FINE_TUNE` before final testing if desired.

## Results and outputs

No measured results are reported here yet. After a full run, use `outputs/metrics.json` and `outputs/classification_report.csv` to document the actual scores. Do not report smoke-test results as final performance.

| Output | Description |
|---|---|
| `baseline.pt` | Best baseline weights |
| `baseline_history.csv` | Training and validation history |
| `classification_report.csv` | Per-class evaluation metrics |
| `confusion_matrix.png` | Classification error visualization |
| `metrics.json` | Summary metrics |
| `test_predictions.csv` | Image-level predictions and scores |
| `brain_mri_resnet18.pt` | Selected model weights and preprocessing metadata |

Optional fine-tuning also produces `fine_tuned.pt` and `fine_tuned_history.csv`. Grad-CAM overlays appear in the notebook.

## Limitations

Exact duplicate detection does not rule out near duplicates or patient overlap. The workflow does not establish patient-level independence, external generalisation, or clinical validity. Grad-CAM is a qualitative explanation, not a segmentation mask; softmax scores are not calibrated clinical probabilities. Dataset provenance and source-specific artefacts may affect measured performance.

## References

- [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- [PyTorch transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391)
- [PyTorch Grad-CAM implementation](https://github.com/jacobgil/pytorch-grad-cam)

## Author

Sayan Debnath | Independent AI and machine learning project
