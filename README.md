# GuardTruth AI - FET312

This repository contains the GuardTruth fake-news classification project.

## Ali Mahdi Salih

Ali's responsibilities:

- Merge and clean the Fake and Real news datasets.
- Remove duplicate and empty records.
- Create stratified 70/15/15 train, validation, and test splits.
- Build a majority baseline and TF-IDF Logistic Regression baseline.
- Train the Bi-LSTM Model A with seeds 42, 123, and 999.
- Save metrics, learning curves, confusion matrices, and model checkpoints.

## Reproduce

1. Create a Python 3.11 virtual environment.
2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Run the complete pipeline:

   ```powershell
   python run_guardtruth.py
   ```

4. Alternatively, run:
   - `notebooks/01_eda_and_preprocessing_ali.ipynb`
   - `notebooks/02_baseline_and_modelA_ali.ipynb`

## Outputs

- `data/processed/train.csv`
- `data/processed/validation.csv`
- `data/processed/test.csv`
- `results/metrics/baseline_results.csv`
- `results/metrics/modelA_results.csv`
- `results/metrics/modelA_summary.csv`
- `results/checkpoints/modelA_seed_*.keras`
- `results/figures/modelA_curves.png`

## Dataset counts

- Raw merge: 44,898 rows
- Training split: 27,370 rows
- Validation split: 5,865 rows
- Test split: 5,865 rows

Rows were removed during cleaning because they were duplicates or had no usable text.
