# Diabetic Retinopathy Grading (APTOS 2019)

CSC 480 final project: KNN/SVM baselines and a CNN with four novelties, scored by quadratic weighted kappa.

| File | What it does |
|---|---|
| `pre_processing.py` | Crops, resizes to 512×512, enhances contrast, masks corners |
| `features.py` → `knn.py`, `svm.py` | Handcrafted features + classical baselines (run locally) |
| `final_notebook.ipynb` | CNN, all novelties, ablation, figures (run in Colab) |
| `splits.csv` | Frozen train/val/test split. **Don't regenerate it.** |

## 1. Prepare the data

1. Download `train.csv` and `train_images/` from [Kaggle](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
2. In `pre_processing.py`, set `train_dir` and `out_dir` (lines 18–19) to your paths, then run it.
3. Zip the output from its parent folder:
   ```bash
   zip -r processed_train_images.zip processed_train_images
   ```

## 2. Set up Google Drive

Create this folder in **My Drive**:

```
MyDrive/CSC480_DR/
├── train.csv
├── splits.csv
├── processed_train_images.zip
├── checkpoints/              # optional: trained CNN weights
└── Santiago_checkpoints/     # optional: class-weighting + adaptive-resolution weights
```

If the folder was shared with you, it won't appear under My Drive by default: go to **Shared with me → right-click `CSC480_DR` → Organize → Add shortcut → My Drive**.

## 3. Run the notebook

1. Open `final_notebook.ipynb` in Colab and set **Runtime → Change runtime type → T4 GPU**.
2. In the config cell, set `ROOT` to your Drive folder. Every other path is built from it:
   ```python
   ROOT = "/content/drive/MyDrive/CSC480_DR"
   ```
3. **Runtime → Run all** and approve the Drive mount.

Any model with a checkpoint in `checkpoints/`, `Santiago_checkpoints/` or `new_checkpoints/` loads instead of retraining. Models without one train from scratch (~15–25 min each on a T4) and save to `CSC480_DR/new_checkpoints/`. Figures are saved to `CSC480_DR/figures/`.

## KNN / SVM (local)

From the repo root, with `processed_train_images/` and `splits.csv` present:

```bash
python features.py   # writes features.npy
python knn.py
python svm.py
```
