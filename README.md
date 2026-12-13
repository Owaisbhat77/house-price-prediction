# House Price Prediction

An ML regression project that predicts house prices (in lakhs) from size, rooms, age, location and
distance from the city centre - across Delhi, Mumbai, Bengaluru, Pune, Srinagar and Jaipur.

## What it does
- Builds a 2,000-house dataset where price follows a realistic logic (Mumbai costs more than Srinagar, older houses cost less)
- Feature engineering: total rooms, is_new flag, one-hot encoded city
- Compares 3 models - Ridge, Random Forest and Gradient Boosting - on MAE, RMSE and R2
- Saves a model comparison table and a feature-importance chart

## Tech used
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## How to run
```bash
pip install -r requirements.txt
python train_model.py
```
Outputs land in `output/` and the dataset in `data/houses.csv`.

## Key findings
- Random Forest and Gradient Boosting both beat Ridge clearly - location interacts with size, and linear models miss that.
- Area and city are by far the strongest features. Bathrooms/BHK matter, but much less than I expected.
- Distance from centre has a steady negative effect in every city.

## Next step
Collect a real listing dataset and see how much messier the results get compared to this clean one.

---
Owais Rashid Bhat - BCA (AI & ML), Lovely Professional University
