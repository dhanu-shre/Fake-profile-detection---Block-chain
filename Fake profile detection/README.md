# FakeShield AI - Fake Profile Detection App

Catch suspicious social media profiles using machine learning and a blockchain-style tamper-evident ledger.

## Tech Stack

- Python + Flask
- Scikit-learn (ML model)
- HTML + CSS
- Blockchain-inspired hash chain for immutable prediction logs

## Features

- Multi-page UI (`Home`, `Detector`, `Analytics`, `Blockchain Log`, `About`)
- Fake profile prediction with risk score and confidence
- Red-flag explanation list for each prediction
- Dashboard analytics (fake/genuine counts and trend summary)
- Blockchain validity check to detect log tampering

## Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the app:
   ```bash
   python app.py
   ```
3. Open:
   [http://127.0.0.1:5000](http://127.0.0.1:5000)

## Notes

- The ML model is trained on synthetic behavior patterns and can be replaced with your real labeled dataset for production-grade accuracy.
