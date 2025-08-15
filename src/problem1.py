from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import DecisionBoundaryDisplay

import pandas as pd
import matplotlib.pyplot as plt

dropped_columns = ["petal length (cm)", "petal width (cm)"]

# Load the iris dataset
features, target = load_iris(return_X_y=True, as_frame=True)

# Output the first few rows of the dataset to understand its structure
# print(features.head())

# Feature engineering: remove 'petal length (cm)' and 'petal width (cm)'
features.drop(columns=dropped_columns, inplace=True)

print(features.head())
print(features.keys())

plot_shape = {
    "rows": 4,
    "cols": 2
}

 
fig1, subplots1 = plt.subplots(nrows=plot_shape['rows'],
                             ncols=plot_shape['cols'])
fig1.suptitle('KNN Accuracy for Different k Values')

fig2, subplots2 = plt.subplots(nrows=plot_shape['rows'],
                             ncols=plot_shape['cols'])
fig2.suptitle('KNN Decision Boundaries for Different k Values')


for i in range(0, (plot_shape['rows'] * plot_shape['cols'])):

    pltx = i // plot_shape['cols']
    plty = i % plot_shape['cols']
    
    # Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(features, target,
                                                        test_size=0.2)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Try different values of k for KNN
    # and evaluate the model's accuracy
    accuracies = []
    for k in range(1, 11):
        model = KNeighborsClassifier(k)
        model.fit(X_train, y_train)
        accuracies.append(model.score(X_test, y_test))

    # Plot the accuracies for different values of k
    subplots1[pltx][plty].plot(range(1, 11), accuracies, marker='o')

    if (pltx == (plot_shape['rows']-1)):
        subplots1[pltx][plty].set_xlabel('Number of Neighbors (k)')

    if (plty == 0):
        subplots1[pltx][plty].set_ylabel('Accuracy')

    subplots1[pltx][plty].set_xticks(range(1, 11))
    

    classifier = Pipeline(steps=[("scaler", StandardScaler()),
                                     ("knn-classifier", KNeighborsClassifier(n_neighbors=k))])
    classifier.fit(X_train, y_train)
    disp = DecisionBoundaryDisplay.from_estimator(classifier, 
                                                    X_test, response_method="predict", 
                                                    xlabel=features.keys()[0], ylabel=features.keys()[1],
                                                    ax=subplots2[pltx][plty])

plt.close(fig1)
plt.show()
