
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from log_reg import pred, grad_des


def preprocess_data(df):
    df.replace('?', np.nan, inplace=True)
    df = df.apply(pd.to_numeric, errors='coerce')
    df.fillna(0, inplace=True)
    df['class'] = df['class'].apply(lambda check: 1 if check == 1 else 0 if check == 0 else np.nan)
    return df


from sklearn.model_selection import train_test_split
def train_split_data(X, y, train_ratio=0.8):
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=train_ratio, shuffle=True, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test


def calculate_f_measure(y_true, y_pred):
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    precision = TP / (TP + FP) if (TP + FP) != 0 else 0
    recall = TP / (TP + FN) if (TP + FN) != 0 else 0
    f_measure = (2 * precision * recall) / (precision + recall) if (precision + recall) != 0 else 0
    return f_measure if not np.isnan(f_measure) else 0



def main():
    # Load data and preprocess
    data = []
    with open('chronic_kidney_disease_full.arff', "r") as f:
        for line in f:
            line = line.replace('\n', '')
            data.append(line.split(','))
    column_names = ['age', 'bp', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo',
                    'pvc', 'wbcc', 'rbcc', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane', 'no_name', 'class']
    df = pd.DataFrame(data[145:], columns=column_names)
    df['class'] = df['class'].map({'ckd': 1, 'notckd': 0, '?': np.nan})
    df = preprocess_data(df)

    # Extract features and target variable
    X = df[['age', 'bgr']].copy()  # Adjust features as needed
    y = df['class']

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_split_data(X, y)

    # Run logistic regression with different regularization parameters
    regularization_parameters = np.arange(-2.0, 4.2, 0.2)
    f_measures_train = []
    f_measures_test = []
    best_f_measure = 0

    for reg_param in regularization_parameters:
        # Initialize theta with different random values in each iteration
        np.random.seed(42)  # Set seed for reproducibility
        theta = np.random.rand(X_train.shape[1])

        # Run gradient descent
        alpha = 0.01
        iterations = 100
        theta = grad_des(X_train, y_train, theta, alpha, 10**reg_param, iterations)

        # Predictions on training set
        y_pred_train = pred(X_train, theta)
        f_measure_train = calculate_f_measure(y_train, (y_pred_train >= 0.5).astype(int))

        # Predictions on test set
        y_pred_test = pred(X_test, theta)
        f_measure_test = calculate_f_measure(y_test, (y_pred_test >= 0.5).astype(int))


        f_measures_train.append(f_measure_train)
        f_measures_test.append(f_measure_test)

        # Update the best F-measure if a higher value is obtained
        new_best_f_measure = max(best_f_measure, f_measure_test)

    # Plot the F-measure as a scatter plot
    plt.scatter(regularization_parameters, f_measures_train, label='training Set', marker='o', color='red')
    plt.scatter(regularization_parameters, f_measures_test, label='test Set', marker='x', color='black')
    plt.xlabel('reg param')
    plt.ylabel('f-measure')
    plt.title('f-measure vs reg param')
    plt.legend()
    plt.show()

    return new_best_f_measure

if __name__ == "__main__":
    new_best_f_measure = main()
    