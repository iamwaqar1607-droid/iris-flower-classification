# Iris Flower Classification 🌸

This project was completed as Task 4 of my Machine Learning internship at Arch Technologies. I built and compared machine learning models to classify iris flowers into three species: Setosa, Versicolor, and Virginica.

The model uses four measurements of each flower — sepal length, sepal width, petal length, and petal width — to make a prediction.

## Dataset

I used the **Iris Species** dataset from Kaggle (`Iris.csv`). It contains 150 flower samples, with 50 samples from each species.

The dataset includes these measurements:

- Sepal length
- Sepal width
- Petal length
- Petal width

The `Id` column is removed because it is only a row identifier. The dataset used in this project has no missing values.

## What I Did

- Loaded and explored the dataset.
- Removed the unnecessary `Id` column and cleaned the species labels.
- Used label encoding to convert the species names into numeric labels.
- Standardized the measurements for models that benefit from scaling.
- Split the data into training and testing sets (80/20), using stratification to keep the species balanced.
- Trained and compared four classification models.
- Used 5-fold cross-validation to compare model performance.
- Evaluated the selected model and saved it for later use.
- Tested the saved model with example flower measurements.

## Models Compared

- Logistic Regression
- K-Nearest Neighbours (5 neighbours)
- Decision Tree (maximum depth of 3)
- Support Vector Machine (RBF kernel)

## Results

The models were compared using test accuracy and 5-fold cross-validation accuracy.

| Model | Test Accuracy | Cross-Validation Accuracy |
|---|---:|---:|
| K-Nearest Neighbours | 93.33% | **97.33%** |
| Decision Tree | 96.67% | 96.00% |
| SVM (RBF) | 96.67% | 96.00% |
| Logistic Regression | 93.33% | 95.33% |

K-Nearest Neighbours had the highest average cross-validation accuracy, so I selected it as the final model. Its test accuracy was 93.33%. The test results showed that the model had difficulty distinguishing a small number of Versicolor and Virginica flowers.

## Visualizations

The script creates these charts:

- `01_pair_plot.png` — compares the flower measurements by species.
- `02_correlation_heatmap.png` — shows correlations between measurements.
- `03_model_comparison.png` — compares test and cross-validation accuracy.
- `04_confusion_matrix.png` — shows the selected model's predictions on the test set.

## Tools and Libraries

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## How to Run

1. Clone or download this repository.
2. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

3. Place `Iris.csv` in the project folder.
4. Run the script:

   ```bash
   python iris_classifier.py --data Iris.csv
   ```

## Files Generated

Running the script generates the charts listed above, `model_comparison.csv`, and `iris_model.pkl` (the saved model and class labels).

## What I Learned

Through this project, I practiced preparing a small classification dataset, scaling features, comparing different algorithms, using stratified train/test splits and cross-validation, interpreting classification results, and saving a trained model.

## Dataset Acknowledgement

The Iris Species dataset was obtained from Kaggle.
