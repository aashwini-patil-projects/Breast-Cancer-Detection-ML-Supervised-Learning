# 1. Import libraries

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
# 2. Load dataset

data = load_breast_cancer()

# Data divide X and Y
X = pd.DataFrame(data.data , columns=data.feature_names)

y = data.target
# 0 means - canser yes (Malignant) and 1 means = cancer NO (Benign)


# 3. Split the data into training and testing sets

X_train, X_test, y_train,y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# test_size = 20 % data used for testing data reamining 80% for model train
#  random_state = 42 means its seed whenever model train at that time takes same type of data should split

# 4. standarad scaling means scale values oin one proper way by using StandadScalar. why use bz model cannot be confused in values
# eg col2 values .00 didgit values and col3 .00000 more digits so make it on one proper way
# need only for X - independant feature(columns) not for Y bz it is already in 1,0 Values
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Model Training

model = LogisticRegression()
model.fit(X_train,y_train)

# 6. Model prediction
y_pred =model.predict(X_test)

# 7. Calculate accuracy model

print(f"Accuracy Score : {accuracy_score(y_test, y_pred) : .4f}")
print("\nClassification Report : \n", classification_report(y_test, y_pred))
print("\n Confusion matrix: \n", confusion_matrix(y_test,y_pred))

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=data.target_names)

disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.show()