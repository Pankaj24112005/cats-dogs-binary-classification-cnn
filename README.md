# Cats vs. Dogs Binary Image Classification (PyTorch)

A pure PyTorch implementation of binary image classification on the **Dogs vs. Cats (`PetImages`)** dataset, designed for **Google Colab**. This project progresses through three stages: a baseline 3-block CNN, an upgraded from-scratch CNN (`BetterCNN`) with modern regularization and scheduling, and transfer learning with a pretrained **ResNet18**.

## Project Goals & Overview
- **Task:** Binary image classification (`0 = Cat`, `1 = Dog`).
- **Framework:** Pure PyTorch (`torch`, `torchvision`, `nn.Module`, `DataLoader`, `transforms.Compose`).
- **Environment:** Google Colab (T4 GPU recommended).
- **Evaluation:** Accuracy, Precision, Recall, and Confusion Matrix on a balanced 5,000-image test split.

---

## Dataset Setup
This notebook uses the Kaggle **Dog and Cat Classification Dataset** via `kagglehub`:

```python
import kagglehub
path = kagglehub.dataset_download("bhavikjikadara/dog-and-cat-classification-dataset")
```

- **Structure:** Loaded with `torchvision.datasets.ImageFolder` expecting `Cat/` and `Dog/` subfolders.
- **Data Cleaning:** Scans for and safely handles corrupt/truncated images (`ImageFile.LOAD_TRUNCATED_IMAGES = True`).
- **Split:** 80% Training / 20% Testing (`random_split` with `torch.Generator().manual_seed(42)`).

---

## Preprocessing & Augmentation
- **Baseline (`CNN`):** Resize to `128x128`, `RandomHorizontalFlip`, `RandomRotation(10)`, `ToTensor()`, and `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`.
- **Upgraded (`BetterCNN`):** `Resize(160x160)` → `RandomResizedCrop(128, scale=(0.8, 1.0))`, `RandomHorizontalFlip`, `ColorJitter(0.15, 0.15, 0.15)`.
- **Transfer Learning (`ResNet18`):** `Resize(256x256)` → `RandomResizedCrop(224, scale=(0.8, 1.0))` with ImageNet normalization (`ResNet18_Weights.DEFAULT`).

---

## Model Progression & Results

| Model | Key Architecture / Training Details | Epochs | Test Accuracy |
| :--- | :--- | :---: | :---: |
| **Baseline `CNN`** | 3 conv blocks (`3 → 32 → 64 → 128`), `16x16x128` flatten, `BCEWithLogitsLoss`, `Adam` | 10 | **86.14%** |
| **`BetterCNN` (2A)** | 4 conv blocks + `BatchNorm2d`, `AdaptiveAvgPool2d((4, 4))`, `Dropout(0.5)`, `AdamW`, `CosineAnnealingLR` | 18 | **93.84%** |
| **`ResNet18` (2B)** | Pretrained `ResNet18` with final `fc` replaced by 1-logit linear head, `AdamW(lr=3e-4)` | 4 | *(Run Cell 15 to record)* |

### Baseline CNN Detailed Metrics (5,000 Test Images)
- **Confusion Matrix:**
  - `TN = 2170` (Cats correctly classified)
  - `FP = 334` (Cats misclassified as Dogs)
  - `FN = 359` (Dogs misclassified as Cats)
  - `TP = 2137` (Dogs correctly classified)
- **Precision:** `0.8648`
- **Recall:** `0.8562`

---

## Key PyTorch Takeaways (CIFAR-10 → Binary Classification)
1. **Single Output Logit:** Changed final layer from `nn.Linear(..., 10)` to `nn.Linear(..., 1)`.
2. **Loss Function:** Switched from `nn.CrossEntropyLoss()` to `nn.BCEWithLogitsLoss()` (combines Sigmoid + Binary Cross-Entropy for numerical stability, so no `Sigmoid` is needed in `forward()`).
3. **Target Shapes:** Converted labels with `labels.float().unsqueeze(1)` to match `(batch_size, 1)`.
4. **Inference Threshold:** Replaced `torch.max(outputs, 1)` with `(torch.sigmoid(outputs) >= 0.5).float()`.

---

## How to Run in Google Colab
1. Open the notebook in Google Colab and enable GPU (**Runtime → Change runtime type → T4 GPU**).
2. Run the cells sequentially:
   - Imports & GPU setup
   - Download & verify `PetImages` dataset
   - Baseline `CNN` training, evaluation, and confusion matrix plot
   - Experiment 2A (`BetterCNN`)
   - Experiment 2B (`ResNet18` transfer learning)
3. Model weights are saved locally as `baseline_cnn.pth` and `better_cnn.pth`.

---

## License
This project is open-source and intended for educational and portfolio use.