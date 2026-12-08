# Hotel Review Aspect Classification

**Name:** Lajeen Adnan  
**Registration no.:** FA24-BBD-039  
**Course:** NLP Semester Project

## Project Description
This project classifies a hotel review sentence into the **aspect** of the hotel it talks about
(for example Staff, Location, Breakfast). It is a **multiclass text classification** project with
8 classes, deployed as a Streamlit web app.

## Dataset
- **Name:** HRAST – Hotel Reviews: Aspects, Sentiments and Topics
- **Source link:** https://www.kaggle.com/datasets/costastziouvas/hotel-reviews-aspects-sentiments-and-topics
- **Input text column:** `text` (review sentence)
- **Target class column:** `aspect`
- **Samples after cleaning:** 10,311 sentences
- **Classes (8):** Location, Staff, Breakfast, Facilities/Amenities, Room, Bathroom/Shower (toilet), Noise, Clean

## Method
1. Loaded the dataset and made one `aspect` column (kept sentences with exactly one topic).
2. Checked missing values and duplicates, and removed duplicates.
3. Cleaned the text: lowercase, removed punctuation and numbers, removed stopwords, lemmatization.
4. Text representation: TF-IDF (5,000 features, unigrams and bigrams).
5. Trained two models: Logistic Regression and Multinomial Naive Bayes.
6. Evaluated with Accuracy, Precision, Recall, F1-score and Confusion Matrix.

## Results
| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 0.952 | 0.952 | 0.952 | 0.952 |
| Naive Bayes | 0.931 | 0.930 | 0.931 | 0.929 |

**Best model:** Logistic Regression (highest F1-score).

## Files in this repository
- `app.py` – Streamlit web app
- `model.pkl` – trained Logistic Regression model
- `vectorizer.pkl` – trained TF-IDF vectorizer
- `requirements.txt` – libraries needed to run the app
- `NLP_Assignment_4_FA24_BBD_039.ipynb` – full notebook (preprocessing, training, evaluation)
- `HRAST.csv` – original dataset

## Run the app on your computer
```
pip install -r requirements.txt
streamlit run app.py
```

## Live app
Deployed link: *(paste your Streamlit link here)*
