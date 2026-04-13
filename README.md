# Iris Flower Classification

This project is a simple machine learning pipeline that classifies the species of Iris flowers based on their sepal and petal dimensions. It uses the famous [Iris dataset](https://archive.ics.uci.edu/ml/datasets/iris) to train a classification model.

## Project Structure
- `Iris.csv`: The dataset containing the features and target species.
- `iris_classification.ipynb`: A Jupyter Notebook containing the data loading, preprocessing, model training, and evaluation steps.

## Dataset
The dataset contains 150 instances of Iris flowers from three different species:
- Iris Setosa
- Iris Versicolour
- Iris Virginica

The features used for classification are:
- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

## Model Details
This project utilizes a **Random Forest Classifier** (`RandomForestClassifier`) from the `scikit-learn` library. The model is trained to predict the `Species` column based on the four morphological features. The dataset is split into training and testing sets (80% training, 20% testing).

## Dependencies
To run the notebook and reproduce the results, you will need the following Python libraries:
- `pandas` (for data manipulation)
- `numpy` (for numerical operations)
- `matplotlib` and `seaborn` (for data visualization)
- `scikit-learn` (for model building and evaluation)

You can install these dependencies using pip:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## How to Run
1. Make sure you have downloaded or cloned this repository along with `Iris.csv` and `iris_classification.ipynb`.
2. Open your terminal or command prompt in the project's root directory.
3. Start a Jupyter Notebook server by running:
   ```bash
   jupyter notebook
   ```
4. Open the `iris_classification.ipynb` file in your browser and run the cells sequentially to observe the data, train the Random Forest model, and evaluate its accuracy.

## Results
The model is evaluated using accuracy score and a classification report (precision, recall, f1-score) to ensure that it generalizes well to unseen data.
