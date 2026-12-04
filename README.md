# December Prototype — E-Commerce Customer Lifetime Value & Segmentation

This submission is an interactive prototype built using **generated synthetic data** for demonstration. It is not trained on real company/customer records.


## Features
- Customer metrics and filters for region, segment, and minimum order frequency
- 90-day Customer Lifetime Value regression using Random Forest
- K-Means customer segmentation using recency, frequency, and historical revenue
- Dashboard charts, segment summary, customer predictions, and CSV download
- Test MAE and R² shown in the methodology expander

## Requirements
Python 3.9+ recommended.


## Run on Windows
1. Extract the ZIP.
2. Open the extracted folder in VS Code.
3. Open Terminal in VS Code.
4. Run:
   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   streamlit run app.py
   ```
5. The dashboard opens in your browser, normally at `http://localhost:8501`.


## Dataset
`data/customer_data.csv` contains 1,500 synthetic customer rows. You can regenerate it with:
```bash
python generate_data.py
```

## Submission disclaimer
Dataset, target values, and model outputs are synthetic for prototype/demo use. Replace with a real anonymized e-commerce dataset before claiming real-world performance.
