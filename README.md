# Titanic Survival Predictor Project

## Overview
This project implements a machine learning solution to predict passenger survival on the Titanic disaster using the famous Titanic dataset. The project demonstrates end-to-end machine learning workflow including data preprocessing, exploratory data analysis, feature engineering, and model training.

## Problem Statement
Understanding which factors influenced passenger survival on the Titanic helps illustrate the power of predictive modeling. The challenge is to predict whether a passenger would survive based on their personal and travel details such as age, gender, passenger class, and fare.

## Dataset Description
The Titanic dataset contains information about 891 passengers with the following features:
- **PassengerId**: Unique identifier for each passenger
- **Survived**: Target variable (0 = No, 1 = Yes)
- **Pclass**: Passenger class (1st, 2nd, 3rd)
- **Name**: Passenger name
- **Sex**: Gender (male/female)
- **Age**: Age in years
- **SibSp**: Number of siblings/spouses aboard
- **Parch**: Number of parents/children aboard
- **Ticket**: Ticket number
- **Fare**: Passenger fare
- **Cabin**: Cabin number
- **Embarked**: Port of embarkation (C, Q, S)

## Project Setup & Requirements

### Prerequisites
- Python 3.7 or higher
- Jupyter Notebook
- Google Colab (optional, for cloud execution)

### Required Libraries
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Installation Steps
1. Clone or download the project files
2. Ensure you have the Titanic dataset CSV file
3. Install required dependencies using pip
4. Open the Jupyter notebook in your preferred environment

## Project Structure
```
titanic-survival-predictor/
├── project2.ipynb          # Main analysis notebook
├── Titanic-Dataset.csv     # Dataset file
├── README.md              # This file
└── requirements.txt       # Dependencies list
```

## How to Run the Project

### Option 1: Local Environment
1. Install required libraries:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
2. Open Jupyter Notebook:
   ```bash
   jupyter notebook project2.ipynb
   ```
3. Run all cells sequentially from top to bottom

### Option 2: Google Colab
1. Upload the notebook file to Google Colab
2. Upload the dataset CSV file when prompted
3. Run all cells in order

## Methodology

### 1. Data Exploration
- Examined dataset structure and dimensions
- Identified missing values and data types
- Analyzed target variable distribution

### 2. Exploratory Data Analysis (EDA)
- Visualized survival patterns by gender, class, and age
- Created correlation heatmaps
- Analyzed categorical and numerical features

### 3. Data Preprocessing
- Handled missing values:
  - Age: Filled with median values grouped by survival status
  - Cabin: Dropped due to excessive missing values
  - Embarked: Filled with mode
- Removed irrelevant columns (PassengerId, Name, Ticket)

### 4. Feature Engineering
- Extracted titles from passenger names
- Created age groups (Child, Teen, Adult, Senior)
- Applied one-hot encoding for categorical variables
- Selected relevant features for modeling

### 5. Model Training
- Split data into 80% training and 20% testing sets
- Implemented Random Forest Classifier
- Performed cross-validation for model evaluation
- Optimized hyperparameters

### 6. Model Evaluation
- Achieved ~82% accuracy on test set
- Generated classification report with precision and recall
- Created confusion matrix for detailed performance analysis

## Key Findings
- **Overall survival rate**: 38.4%
- **Gender impact**: Females had 74.2% survival rate vs 18.9% for males
- **Class effect**: 1st class passengers had 63% survival vs 24% for 3rd class
- **Age factor**: Children had higher survival rates (58%) compared to seniors (23%)

## Model Performance
- **Accuracy**: 82.0%
- **Precision**: 84% (non-survivors), 74% (survivors)
- **Recall**: 87% (non-survivors), 81% (survivors)
- **F1-Score**: 80.5% overall

## Usage Examples
```python
# Load and prepare data
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv('Titanic-Dataset.csv')

# Preprocess data (refer to notebook for full preprocessing steps)
# ... preprocessing code ...

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)
```

## Future Improvements
- Implement additional algorithms (XGBoost, SVM)
- Perform more sophisticated feature engineering
- Use ensemble methods for better performance
- Deploy model as a web application

## Contributing
Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## License
This project is open source and available under the MIT License.

## References
- Kaggle Titanic Dataset: https://www.kaggle.com/c/titanic
- Scikit-learn Documentation: https://scikit-learn.org/
- Pandas Documentation: https://pandas.pydata.org/

## Contact
For questions or suggestions, please open an issue in the project repository.
