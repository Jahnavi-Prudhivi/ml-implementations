import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split


def linear_svm_classifier(train_features, test_features, train_labels, test_labels):
    svm_linear = SVC(kernel='linear')
    return assess_classifier_performance(svm_linear, train_features, test_features, train_labels, test_labels)

def sigmoid_activation(z):
    return 1 / (1 + np.exp(-z))

def compute_logistic_cost(features, labels, weights, regularization_param):
    num_samples = len(labels)
    hypothesis = sigmoid_activation(features @ weights)
    neg_log_likelihood = -1 / num_samples * (labels.T @ np.log(hypothesis) + (1 - labels).T @ np.log(1 - hypothesis))
    reg_term = (regularization_param / (2 * num_samples)) * np.sum(weights[1:] ** 2)
    cost = neg_log_likelihood + reg_term
    return cost

def make_predictions(features, weights):
    return sigmoid_activation(features @ weights) >= 0.5

def calculate_f1_measure(true_labels, predicted_labels):
    return f1_score(true_labels, predicted_labels)

def split_data_train_test(features, labels, train_ratio=0.8, random_seed=None):
    return train_test_split(features, labels, train_size=train_ratio, random_state=random_seed)

def standardize_input(train_features, test_features):
    mean = np.mean(train_features, axis=0)
    std_dev = np.std(train_features, axis=0)
    train_features_std = (train_features - mean) / std_dev
    test_features_std = (test_features - mean) / std_dev
    return train_features_std, test_features_std

def add_intercept(features):
    return np.c_[np.ones(features.shape[0]), features]

def initialize_weights(num_features):
    return np.zeros(num_features)


def gradient_descent_optimizer(features, labels, weights, learning_rate, regularization_param, num_iterations):
    num_samples = len(labels)
    cost_history = np.zeros(num_iterations)
    
    for i in range(num_iterations):
        hypothesis = sigmoid_activation(features @ weights)
        errors = hypothesis - labels
        
        # Compute gradient and regularization term
        gradient = (features.T @ errors) / num_samples
        reg_term = (regularization_param / num_samples) * weights[1:]
        gradient += np.concatenate([[0], reg_term])
        
        # Update weights using the gradient
        weights -= learning_rate * gradient
        
        # Compute and store the cost
        cost_history[i] = compute_logistic_cost(features, labels, weights, regularization_param)
    
    return weights, cost_history



def logistic_regression_model(features, labels, learning_rate, regularization_param, num_iterations):
    num_features = features.shape[1]

    # Initialize weights
    weights = initialize_weights(num_features)
    
    # Train logistic regression model
    trained_weights = train_logistic_regression(features, labels, weights, learning_rate, regularization_param, num_iterations)
    
    return trained_weights


def train_logistic_regression(features, labels, weights, learning_rate, regularization_param, num_iterations):
    features_intercept = add_intercept(features)
    weights, _ = gradient_descent_optimizer(features_intercept, labels, weights, learning_rate, regularization_param, num_iterations)
    return weights


def assess_classifier_performance(classifier, train_features, test_features, train_labels, test_labels):
    classifier.fit(train_features, train_labels)
    train_predictions = classifier.predict(train_features)
    test_predictions = classifier.predict(test_features)
    f1_measure_train = calculate_f1_measure(train_labels, train_predictions)
    f1_measure_test = calculate_f1_measure(test_labels, test_predictions)
    return f1_measure_train, f1_measure_test


def preprocess_input_data(input_features):
    input_features.replace('?', np.nan, inplace=True)
    input_features = input_features.apply(pd.to_numeric, errors='coerce')
    input_features.fillna(0, inplace=True)
    return input_features


def main():
    # Load the data from chronic_kidney_disease_full.arff file
    data = []
    with open('chronic_kidney_disease_full.arff', "r") as file: 
        for line in file: 
            line = line.replace('\n', '')
            data.append(line.split(','))
    column_names = ['age', 'bp', 'al', 'su', 'rbc', 'pc','pcc', 'ba', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pvc', 'wbcc', 'rbcc', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane', 'no_name', 'class']
    df = pd.DataFrame(data[145:], columns=column_names)

    # Map 'ckd' and 'notckd' to 1 and 0 for the 'class' attribute
    df['class'] = df['class'].map({'ckd': 1, 'notckd': 0, '?': 'NaN'})

    # Preprocess and encode the data
    input_features = preprocess_input_data(df)
    input_features = input_features.dropna(how='all', axis=0)
    output_labels = input_features['class'].values
    input_features = input_features.drop('class', axis=1).values

    # Split the data into training and testing sets
    train_features, test_features, train_labels, test_labels = split_data_train_test(input_features, output_labels)

    # Support Vector Machine with linear kernel
    svm_linear = SVC(kernel='linear')
    f1_measure_train_svm_linear, f1_measure_test_svm_linear = assess_classifier_performance(svm_linear, train_features, test_features, train_labels, test_labels)

    print("Support Vector Machine with Linear Kernel:")
    print("F1 measure on training set:", f1_measure_train_svm_linear)
    print("F1 measure on test set:", f1_measure_test_svm_linear)

if __name__ == "__main__":
    main()