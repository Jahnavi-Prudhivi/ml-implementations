from log_reg import pred, grad_des
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np



def f_measure_criteria(y_true, y_pred):
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    precision = TP / (TP + FP) if (TP + FP) != 0 else 0
    recall = TP / (TP + FN) if (TP + FN) != 0 else 0
    f_measure = (2 * precision * recall) / (precision + recall) if (precision + recall) != 0 else 0
    return f_measure if not np.isnan(f_measure) else 0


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


def standardize_features(X):
    scaler = StandardScaler()
    standardized_X = scaler.fit_transform(X)
    return pd.DataFrame(standardized_X, columns=X.columns)


def main():
    data = []
    with open('chronic_kidney_disease_full.arff', "r") as f:
        for line in f:
            line = line.replace('\n', '')
            data.append(line.split(','))
    column_names = ['age', 'bp', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo',
                    'pvc', 'wbcc', 'rbcc', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane', 'no_name', 'class']
    df = pd.DataFrame(data[145:], columns=column_names)
    df['class'] = df['class'].map({'ckd': 1, 'notckd': 0, '?': 'NaN'})
    df = preprocess_data(df)


    X = df[['age', 'bgr']].copy() 
    y = df['class']

    X_standardized = standardize_features(X)

    X_train_data, X_test_data, y_train_data, y_test_data = train_split_data(X_standardized, y)

    regularization_parameters = np.arange(-2.0, 4.2, 0.2)
    f_measures_train = []
    f_measures_test = []
    test_f_measure = 0

    for reg_param in regularization_parameters:
       
        theta = np.random.rand(X_train_data.shape[1])

       
        alpha = 0.01
        iterations = 100
        theta = grad_des(X_train_data, y_train_data, theta, alpha, 10**reg_param, iterations)

       
        y_pred_train = pred(X_train_data, theta)
        f_measure_train = f_measure_criteria(y_train_data, (y_pred_train >= 0.5).astype(int))

    
        y_pred_test = pred(X_test_data, theta)
        f_measure_test = f_measure_criteria(y_test_data, (y_pred_test >= 0.5).astype(int))

        f_measures_train.append(f_measure_train)
        f_measures_test.append(f_measure_test)   
        final_f_measure = max(test_f_measure, f_measure_test)
    plt.scatter(regularization_parameters, f_measures_train, label='training set standardized', marker='o', color='green')
    plt.scatter(regularization_parameters, f_measures_test, label='test set standardized', marker='x', color='blue')
    plt.xlabel('reg param')
    plt.ylabel('f-measure')
    plt.title('f-measure vs reg param')
    plt.legend()
    plt.show()
    return final_f_measure
if __name__ == "__main__":
    final_f_measure = main()