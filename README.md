# Earthquake Magnitude Forecasting with a Custom Transformer

Predicts the Richter magnitude of the next earthquake from the 30 events before it, with a Transformer encoder built from scratch in PyTorch.

## Results

| Model | MAE | RMSE |
|---|---|---|
| Custom Transformer encoder (PyTorch) | 0.31 | 0.41 |

Errors are in Richter magnitude units on the validation set. The dataset is small (1,000 events), so treat these as early results.

## How it works

1. **Features:**
   - numbers: latitude, longitude, depth, distance and several magnitude scales (xm, md, mw, ms, mb), scaled with `MinMaxScaler`
   - categories: country, area and direction, label-encoded and fed through learned embeddings
   - time: year, month, day, hour and a weekend flag
2. **Model:** embeddings and numeric features are projected to 256 dimensions, a positional encoding is added, then 2 Transformer encoder layers with 4 attention heads read the sequence. A linear head predicts the next magnitude.
3. **Training:** up to 50 epochs with early stopping (patience 10). Training and validation loss curves are plotted in the notebook.

## Tech stack

Python, PyTorch, pandas, NumPy, scikit-learn, Matplotlib and Seaborn.

## Run it yourself

```bash
git clone https://github.com/Ga-lib/Earthquake-Forecasting-Transformer.git
cd Earthquake-Forecasting-Transformer
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Earthquake-Forecasting-Transformer.ipynb
```

The notebook was written in Google Colab. Skip the cells that mount Google Drive (`from google.colab import drive`) and point the loading cell at your own copy of the data.
Training is much faster on a GPU.

## License

MIT, see [LICENSE](LICENSE).
