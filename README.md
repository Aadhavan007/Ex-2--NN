<H3>Name: M AADHAVAN NAGARAJAN</H3>
<H3>Register no: 212225040001</H3>
<H3>Date: 03-12-2026</H3>
<H3>Experiment No. 2 </H3>
## Implementation of Perceptron for Binary Classification
# AIM:
To implement a perceptron for classification using Python<BR>

# EQUIPMENTS REQUIRED:
Hardware – PCs
Anaconda – Python 3.7 Installation / Google Colab /Jupiter Notebook

# RELATED THEORETICAL CONCEPT:
A Perceptron is a basic learning algorithm invented in 1959 by Frank Rosenblatt. It is meant to mimic the working logic of a biological neuron. The human brain is basically a collection of many interconnected neurons. Each one receives a set of inputs, applies some sort of computation on them and propagates the result to other neurons.<BR>
A Perceptron is an algorithm used for supervised learning of binary classifiers.Given a sample, the neuron classifies it by assigning a weight to its features. To accomplish this a Perceptron undergoes two phases: training and testing. During training phase weights are initialized to an arbitrary value. Perceptron is then asked to evaluate a sample and compare its decision with the actual class of the sample.If the algorithm chose the wrong class weights are adjusted to better match that particular sample. This process is repeated over and over to finely optimize the biases. After that, the algorithm is ready to be tested against a new set of completely unknown samples to evaluate if the trained model is general enough to cope with real-world samples.<BR>
The important Key points to be focused to implement a perceptron:
Models have to be trained with a high number of already classified samples. It is difficult to know a priori this number: a few dozen may be enough in very simple cases while in others thousands or more are needed.
Data is almost never perfect: a preprocessing phase has to take care of missing features, uncorrelated data and, as we are going to see soon, scaling.<BR>
Perceptron requires linearly separable samples to achieve convergence.
The math of Perceptron. <BR>
If we represent samples as vectors of size n, where ‘n’ is the number of its features, a Perceptron can be modeled through the composition of two functions. The first one f(x) maps the input features  ‘x’  vector to a scalar value, shifted by a bias ‘b’
f(x)=w.x+b
 <BR>
A threshold function, usually Heaviside or sign functions, maps the scalar value to a binary output:

 


<img width="283" alt="image" src="https://github.com/Lavanyajoyce/Ex-2--NN/assets/112920679/c6d2bd42-3ec1-42c1-8662-899fa450f483">


Indeed if the neuron output is exactly zero it cannot be assumed that the sample belongs to the first sample since it lies on the boundary between the two classes. Nonetheless for the sake of simplicity,ignore this situation.<BR>


# ALGORITHM:
STEP 1: Importing the libraries<BR>
STEP 2:Importing the dataset<BR>
STEP 3:Plot the data to verify the linear separable dataset and consider only two classes<BR>
STEP 4:Convert the data set to scale the data to uniform range by using Feature scaling<BR>
STEP 4:Split the dataset for training and testing<BR>
STEP 5:Define the input vector ‘X’ from the training dataset<BR>
STEP 6:Define the desired output vector ‘Y’ scaled to +1 or -1 for two classes C1 and C2<BR>
STEP 7:Assign Initial Weight vector ‘W’ as 0 as the dimension of ‘X’
STEP 8:Assign the learning rate<BR>
STEP 9:For ‘N ‘ iterations ,do the following:<BR>
        v(i) = w(i)*x(i)<BR>
         
        W (i+i)= W(i) + learning_rate*(y(i)-t(i))*x(i)<BR>
STEP 10:Plot the error for each iteration <BR>
STEP 11:Print the accuracy<BR>
# PROGRAM:
```
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd
import csv
import numpy as np

columns = [
    'id', 'diagnosis',
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
    'smoothness_mean', 'compactness_mean', 'concavity_mean',
    'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se',
    'smoothness_se', 'compactness_se', 'concavity_se',
    'concave_points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst',
    'smoothness_worst', 'compactness_worst', 'concavity_worst',
    'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

d = pd.read_csv('wdbc.data', header=None, names=columns)
print("Breast Cancer Dataset Content:")
print()
print(d.head())
print()
print("To check whether there is any null value:")
print(d.isnull().values.any())
print()
X=d.drop(['id','diagnosis'],axis=1)
y=d['diagnosis']
print("After Dropping off unwanted content from the Dataset:")
print()
print(X.head())
print()
print(y.head())

xtrain,xtest,ytrain,ytest=train_test_split(X,y,test_size=0.25)

scaler=StandardScaler()

xtrainscaler=scaler.fit_transform(xtrain)
xtestscaler=scaler.transform(xtest)
ytrain = ytrain.map({'M': 1, 'B': -1}).values
ytest = ytest.map({'M': 1, 'B': -1}).values
xtrainscaled_data = pd.DataFrame(xtrainscaler, columns=xtrain.columns)

print()
print("After Normalising and spliting of data from the Dataset:")
print()
print(xtrainscaled_data.head())


class Perceptron:
    def __init__(self,learning_rate=0.1):
        self.learning_rate =learning_rate
        self._b=0
        self._w=None
        self.misclassified_samples=[]
        
    def fit(self, x, y, n_iter):
        self._w = np.zeros(x.shape[1])
        
        for _ in range(n_iter):
            errors=0
            for xi,yi in zip(x,y):
                update=self.learning_rate*(yi-self.predict(xi))
                self._b+=update
                self._w+=update*xi
                errors+=int(update!=0.0)
            self.misclassified_samples.append(errors)
            
    def f(self, x):
        return np.dot(x, self._w) + self._b

    def predict(self, x):
        return np.where(self.f(x) >= 0, 1, -1)

model = Perceptron(learning_rate=0.01)

model.fit(xtrainscaler, ytrain, n_iter=100)

print("Model Training Completed!")
print("Weights:", model._w)
print("Bias:", model._b)

ypred = model.predict(xtestscaler)

accuracy = np.mean(ypred == ytest) * 100

print("Predicted Values:", ypred)
print("Actual Values:", ytest)
print("Accuracy:", accuracy, "%")

import matplotlib.pyplot as plt

plt.plot(range(1, 101), model.misclassified_samples)
plt.xlabel("Iterations")
plt.ylabel("Number of Misclassified Samples")
plt.title("Perceptron Training Errors")
plt.show()
```

# OUTPUT:

    <img width="1266" height="400" alt="image" src="https://github.com/user-attachments/assets/70dc1ef1-8ec7-4776-92c8-5f40bb942450" />
    <img width="1252" height="405" alt="image" src="https://github.com/user-attachments/assets/4ebe22a6-8bfc-4686-9ad4-689c493b06f4" />
    <img width="1241" height="392" alt="image" src="https://github.com/user-attachments/assets/1a8a5911-a300-443b-94a6-cf097e51283f" />
    <img width="1281" height="402" alt="image" src="https://github.com/user-attachments/assets/1c73ed30-c675-4af8-81ef-cce7afe6e468" />
    <img width="1251" height="402" alt="image" src="https://github.com/user-attachments/assets/10ca01d4-c3e3-4b49-bf69-3b57ced9eff2" />
    <img width="1248" height="405" alt="image" src="https://github.com/user-attachments/assets/5388ff67-03d3-4c0c-9f07-ee96b6707fe6" />
    <img width="1115" height="346" alt="image" src="https://github.com/user-attachments/assets/b4b2a092-d319-497b-9090-a6f3f0e08a25" />
    <img width="1255" height="286" alt="image" src="https://github.com/user-attachments/assets/4d5830c2-1783-4a08-a3f4-f2abf433e00a" />


# RESULT:
 Thus, a single layer perceptron model is implemented using python to classify Iris data set.

 
