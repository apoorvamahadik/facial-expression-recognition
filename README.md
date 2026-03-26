# Facial Expression Recognition

CNN-based classifier for 7 facial emotions using the FER-2013 dataset, with a Flask web demo.

**Emotions:** Angry · Disgust · Fear · Happy · Sad · Surprise · Neutral  
**Architecture:** ResNet-style CNN (residual blocks, BatchNorm, GlobalAvgPool)  
**Demo:** Drag-and-drop image upload → face detection → emotion classification with probability bars

---

## Project Structure

```
facial-expression-recognition/
├── src/
│   ├── model.py        # ResNet-style CNN architecture
│   ├── data.py         # FER-2013 loader + tf.data pipeline
│   ├── train.py        # Training script with callbacks & evaluation
│   └── predict.py      # Inference module + CLI
├── templates/
│   └── index.html      # Flask web demo UI
├── static/uploads/     # Temporary upload storage (auto-cleared)
├── notebooks/
│   └── explore.ipynb   # EDA + quick training notebook
├── models/             # Saved checkpoints (gitignored)
├── data/               # FER-2013 CSV (gitignored — download from Kaggle)
├── app.py              # Flask application
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/apoorvamahadik/facial-expression-recognition.git
cd facial-expression-recognition
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Dataset

1. Download `fer2013.csv` from [Kaggle FER-2013](https://www.kaggle.com/datasets/msambare/fer2013)
2. Place it at `data/fer2013.csv`

---

## Training

```bash
python src/train.py \
  --csv_path data/fer2013.csv \
  --output_dir models \
  --epochs 100 \
  --batch_size 64 \
  --lr 1e-3
```

Outputs saved to `models/`:
- `best_model.keras` — best validation checkpoint
- `final_model.keras` — end-of-training weights
- `training_curves.png` — loss/accuracy plots
- `confusion_matrix.png` — per-class confusion matrix
- `training_log.csv` — epoch-by-epoch metrics

---

## CLI Inference

```bash
python src/predict.py --model models/best_model.keras --image path/to/face.jpg
```

---

## Web Demo

```bash
MODEL_PATH=models/best_model.keras python app.py
```

Open [http://localhost:5000](http://localhost:5000), drop in a face image, and click **Analyse**.

---

## Results

| Metric | Value |
|--------|-------|
| Val Accuracy | ~65–68% (FER-2013 human-level ≈ 65%) |
| Architecture | ResNet-style CNN, ~3M params |
| Input | 48×48 grayscale |
| Training | 100 epochs, AdamW, cosine LR decay |

---

## Publication

This project extends research from:  
**Stock Price Prediction using LSTM and ARIMA** — [IEEE Xplore](https://ieeexplore.ieee.org/document/9532655)

---

## Author

**Apoorva Mahadik** — [Portfolio](https://apoorvamahadik.github.io) · [LinkedIn](https://linkedin.com/in/apoorva-mahadik) · [GitHub](https://github.com/apoorvamahadik)  
M.S.E. Computer Science, Johns Hopkins University
