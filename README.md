Machine Learning Mini-Projects

This repository contains 5 supervised learning tasks, each applied to a different dataset. The models include Logistic Regression (binary & multiclass) and k-Nearest Neighbors (classification & regression).

📂 Datasets

Datasets are available in the shared Google Drive link.
https://drive.google.com/drive/folders/1q9R6L2GNUX3dpI7Y5QwNBnVCMorCBHN0?usp=sharing 

🔹 1) Email Spam — Logistic Regression (Binary)

Dataset columns:

word_free, word_offer, word_click, num_links, num_caps, sender_reputation, is_spam

Task:

Fit is_spam ~ features using Logistic Regression (with feature scaling).

Metrics reported:

Accuracy

Precision

Recall

F1-score

ROC-AUC

Confusion Matrix

🔹 2) Customer Churn — Logistic Regression (Binary)

Dataset columns:

tenure_months, monthly_charges, support_tickets, is_premium, avg_usage_hours, churn

Task:

Fit churn ~ tenure_months + monthly_charges + support_tickets + is_premium + avg_usage_hours using Logistic Regression (with feature scaling).

Metrics reported:

Accuracy

Precision

Recall

F1-score

ROC-AUC

Confusion Matrix

🔹 3) Disease Stage — Multiclass Logistic Regression

Dataset columns:

age, b1, b2, b3, b4, stage (with stage ∈ {0,1,2})

Task:

Fit Multinomial Logistic Regression.

Metrics reported:

Accuracy

Macro-F1

Weighted-F1

Confusion Matrix

🔹 4) Flowers — k-NN Classification with Cross-Validation

Dataset columns:

sepal_length, sepal_width, petal_length, petal_width, species

Task:

Fit k-NN classifier with features (sepal_length, sepal_width, petal_length, petal_width).

Use 5-fold CV to choose best k ∈ {1,3,…,25}.

Metrics reported:

Best k

CV score

Test accuracy

Confusion Matrix

🔹 5) Airbnb Prices — k-NN Regression with Cross-Validation

Dataset columns:

size_m2, distance_center_km, rating, num_reviews, price

Task:

Fit k-NN regressor with scaled features.

Use 5-fold CV to choose best k ∈ {1,3,…,25}.

Metrics reported:

CV RMSE

Test RMSE

Test R²

⚙️ Requirements

Python 3.8+

Libraries:

pip install pandas numpy scikit-learn matplotlib seaborn

🚀 How to Run

Clone the repository and download datasets from the Google Drive link.

Run each script (spam.py, churn.py, disease_stage.py, flowers_knn.py, airbnb_knn.py).

Results will be printed in the console with metrics and confusion matrices.