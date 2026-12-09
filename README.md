# 🧬 Clinical Trial Disease Classifier

An end-to-end **Machine Learning & NLP** project that classifies clinical trial summaries into **8 disease categories** and displays related conditions and treatments in an interactive **Streamlit** web app.

## 📌 Project Overview

Medical registries like ClinicalTrials.gov contain tens of thousands of study descriptions. Manually sorting them by disease takes time. This project automates that process:

1. **Cleans & preprocesses** over 60,000 clinical trial summaries.
2. **Converts text into numbers** using TF-IDF.
3. **Trains and compares 9 ML models**, selecting **Linear SVM (95.36% accuracy)**.
4. **Serves live predictions** and dataset insights in a multi-page **Streamlit** app.

## 🩺 Disease Categories (8)

* Breast Cancer
* Type 2 Diabetes
* COVID-19
* Anxiety
* COPD
* Rheumatoid Arthritis
* Glaucoma
* Sickle Cell Anemia

## 📁 Project Files

| File | Purpose |
| :--- | :--- |
| `cleaning.ipynb` | Removes duplicate summaries, handles missing values, and standardizes disease names (`60,337` → `60,064` rows). |
| `eda.ipynb` | Explores class distribution, summary lengths, and common conditions/treatments across the 8 diseases. |
| `preprocessing.ipynb` | Lowercases text, removes punctuation/stop words, and applies WordNet lemmatization. |
| `vectorization_and_model_training.ipynb` | Runs TF-IDF vectorization, trains 9 models on an 80/20 split, and exports the best model (`Linear SVM`). |
| `prediction_system.ipynb` | Tests the saved model on custom sentences and unseen rows, and documents model limitations. |
| `final_pipeline.py` | Reusable Python module that loads `models/model.pkl` and exposes `clean_text()` and `predict_disease()`. |
| `app.py` | Streamlit web app with **Home**, **Dashboard**, and **Prediction** pages. |
| `models/` | Folder containing `model.pkl`, `model_results.csv`, and `confusion_matrix.csv`. |

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Linear SVM** | **95.36%** | **95.42%** | **95.36%** | **95.35%** |
| SGD Classifier | 95.14% | 95.24% | 95.14% | 95.13% |
| Ridge Classifier | 94.91% | 95.02% | 94.91% | 94.90% |
| Logistic Regression | 94.71% | 94.81% | 94.71% | 94.69% |
| Random Forest | 94.16% | 94.30% | 94.16% | 94.13% |


## 🚀 How to Run Locally

 **Install the required packages**

   ```bash
   pip install streamlit pandas scikit-learn nltk matplotlib seaborn
   ```

 **Run the Streamlit app**

   ```bash
   streamlit run app.py
   ```
