# Banknote Authentication System

CCS4602 Machine Learning group project. A Streamlit application that uses a
trained MLP to predict whether a banknote is authentic or inauthentic.

## Run the application

1. Open a terminal in this folder.
2. Install the packages: `python -m pip install -r requirements.txt`
3. Start the application: `python -m streamlit run app.py`

The trained model (Config 2) is already in the `artifacts` folder. To train all
four configurations again, run `python train_model.py`.

## Run the tests

`python test_app.py`

## Dataset

Lohweg, V. (2012). Banknote Authentication [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C55P57

`data/data_banknote_authentication.txt` holds the original 1,372 records.
Training removes 24 duplicate rows, which leaves 1,348.
Class 0 is treated as authentic and class 1 as inauthentic.
