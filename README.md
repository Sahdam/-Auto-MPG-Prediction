# Auto MPG Prediction Project

## 1. Introduction
This project focuses on predicting the Miles Per Gallon (MPG) of cars using various machine learning techniques. The goal is to build models that can accurately estimate fuel efficiency based on car specifications. We explore classic linear regression, tree-based models, and a simple neural network with PyTorch.

## 2. Dataset
The dataset used is `auto-mpg.csv`, which contains information about various car models, including their MPG, cylinders, displacement, horsepower, weight, acceleration, model year, and origin.

### 2.1 Data Loading and Initial Inspection
- The dataset was loaded using pandas, with columns assigned descriptive names: `mpg`, `cylinders`, `displacetment`, `horsepower`, `weight`, `acceleration`, `model year`, `origin`, and `car name`.
- Initial inspection (`auto.info()`) revealed:
    - `mpg` and `horsepower` columns had missing values.
    - `cylinders` and `model year` were `float64` but should be `int`.
    - `origin` was `float64` but represents categorical data (country codes).

### 2.2 Data Preprocessing
- **Data Type Conversion**: 
    - `cylinders` and `model year` were converted to `int`.
    - `origin` was converted to `string` (object type) for categorical mapping.
- **Missing Value Handling**: 
    - Missing values in `horsepower` were imputed with the column's mean.
    - Remaining rows with missing `mpg` values were dropped, resulting in a clean dataset of 398 entries.
- **Feature Engineering**: 
    - A new column `origin_name` was created by mapping numerical `origin` codes to descriptive names ('USA', 'Europe', 'Japan').

## 3. Exploratory Data Analysis (EDA)

### 3.1 Descriptive Statistics
- `auto.describe()` provided statistical summaries for numerical features, highlighting ranges, means, and standard deviations.
- `auto.describe(include='object')` summarized categorical features, showing unique values and top categories.

### 3.2 Target Variable Distribution (`mpg`)
- A histogram of `mpg` showed a distribution partially skewed to the right, but generally fair for analysis.
- Outliers in `mpg` were identified and removed using the Interquartile Range (IQR) method (though the original `auto` DataFrame was used for subsequent modeling, demonstrating the outlier detection process).

### 3.3 Correlation Analysis
- A heatmap of numerical features revealed significant correlations:
    - `weight`, `displacetment`, and `horsepower` are strongly negatively correlated with `mpg`.
    - `horsepower` and `displacetment` are strongly positively correlated with each other (multicollinearity concern).
- Regression plots visualized these relationships:
    - `weight` vs `mpg`: Strong negative correlation.
    - `displacetment` vs `mpg`: Strong negative correlation.
    - `horsepower` vs `mpg`: Strong negative correlation.
    - `horsepower` vs `displacetment`: Strong positive correlation.

### 3.4 Relationship with MPG (Categorical Features)
- **Origin vs MPG**: Cars from Japan and Europe generally have higher average MPG compared to cars from the USA.
- **Cylinders vs MPG**: As the number of cylinders increases, the average MPG tends to decrease.
- **Model Year vs MPG**: There is a clear trend showing that newer model years generally have higher average MPG, indicating technological improvements over time.

## 4. Machine Learning Models

### 4.1 Simple Linear Regression (Single Feature)
- **Objective**: Predict `mpg` using only `displacetment`.
- **Data Split**: Manual split with 80% for training and 20% for testing.
- **Model**: `LinearRegression` from `sklearn.linear_model`.
- **Results on Test Set**:
    - R-squared (Training): 0.69
    - Coefficient: -0.05, Intercept: 32.22 (Equation: `y = -0.05 * x + 32.22`)
    - Mean Squared Error (MSE): 64.99
    - Mean Absolute Error (MAE): 6.65
    - Percentage Error (MAE/mean_mpg): 28.28% (High, indicating poor performance on unseen data)
    - R-squared (Testing): -0.81 (A negative R-squared indicates the model performs worse than simply predicting the mean, suggesting issues with the test split or model simplicity).

### 4.2 Intermediate Models (Multiple Features with Pipeline)
- **Features Used**: `displacetment`, `weight`, `acceleration`, `model year`, `origin_name`. (`car name`, `origin`, and `cylinders`, `horsepower` were dropped due to multicollinearity or lack of variation).
- **Data Split**: `train_test_split` with 80% training, 20% testing, `random_state=42`.
- **Preprocessing Pipeline**: `ColumnTransformer` with `StandardScaler` for numerical features (`displacetment`, `weight`, `acceleration`) and `OneHotEncoder` for categorical features (`model year`, `origin_name`).

#### 4.2.1 Linear Regression (with Pipeline)
- **Model**: `LinearRegression` integrated into a `Pipeline`.
- **Results on Test Set**:
    - R-squared (Training): 0.85
    - Mean Absolute Error (MAE): 2.33
    - Percentage Error (MAE/mean_mpg): 9.94% (Significant improvement)
    - Mean Squared Error (MSE): 8.46
    - R-squared (Testing): 0.84

#### 4.2.2 Decision Tree Regressor (with Pipeline)
- **Model**: `DecisionTreeRegressor` integrated into a `Pipeline`.
- **Results on Test Set**:
    - R-squared (Training): 1.0 (Potential overfitting on training data)
    - Mean Absolute Error (MAE): 2.24
    - Mean Squared Error (MSE): 11.71
    - R-squared (Testing): 0.78

#### 4.2.3 Random Forest Regressor (with Pipeline)
- **Model**: `RandomForestRegressor` integrated into a `Pipeline`.
- **Results on Test Set**:
    - R-squared (Training): 0.97
    - R-squared (Testing): 0.88 (Best R-squared among traditional ML models)
    - Mean Absolute Error (MAE): 1.86 (Best MAE among traditional ML models)
    - Percentage Error (MAE/mean_mpg): 7.93%
    - Mean Squared Error (MSE): 6.30 (Best MSE among traditional ML models)

### 4.3 Deep Learning Model (PyTorch Neural Network)
- **Features Used**: `displacetment`, `weight`, `acceleration`, `model year`. (`origin_name` was excluded for simplicity in this specific PyTorch setup).
- **Preprocessing**: `StandardScaler` applied to numerical features, then converted to PyTorch tensors.
- **Model Architecture**: A simple feedforward neural network with one hidden layer (16 neurons) and ReLU activation.
- **Training**: 
    - Loss Function: Mean Squared Error (`nn.MSELoss`).
    - Optimizer: Adam (`torch.optim.Adam`) with learning rate `0.001` and `weight_decay=1e-4`.
    - Epochs: 1000.
- **Results**:
    - Train Loss (MSE): 102.35
    - Test Loss (MSE): 91.35
    - Root Mean Squared Error (RMSE) on Test Set: 9.56 (Comparable to initial simple linear regression, but without one-hot encoding categorical features, limiting its performance).

## 5. Conclusion & Future Work

- The **Random Forest Regressor** demonstrated the best performance among the models, achieving an R-squared of 0.88 and a low MAE of 1.86 on the test set. This indicates it is the most robust model for predicting MPG based on the selected features and preprocessing.
- The PyTorch neural network, while a good demonstration, had limited performance due to the simplified feature set (excluding one-hot encoded categorical features). Incorporating categorical features correctly into the neural network would likely improve its performance.

### Future Enhancements:
- **Hyperparameter Tuning**: Optimize hyperparameters for all models (especially Random Forest and the Neural Network) using techniques like GridSearchCV or RandomizedSearchCV.
- **Feature Engineering**: Explore more advanced feature engineering, such as interaction terms between features.
- **Cross-Validation**: Implement k-fold cross-validation for more robust model evaluation.
- **Advanced Deep Learning**: Experiment with more complex neural network architectures, including embeddings for categorical features, and different activation functions or optimizers.
- **Model Interpretability**: Use tools like SHAP or LIME to understand individual feature contributions to model predictions, especially for tree-based models.

## 6. Usage
The notebook walks through each step of the analysis and model development. The `predict_mpg` function can be used to get predictions for new car specifications using the trained Random Forest model:

```python
# Example usage of the prediction function
# predict_mpg(displacetment, weight, acceleration, model_year, origin_name)
predicted_mpg = predict_mpg(233.0, 4000.0, 12.0, "70", "USA")
print(f"Predicted MPG: {predicted_mpg}")
```
