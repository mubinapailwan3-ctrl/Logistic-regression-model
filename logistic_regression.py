#import libraries numpy and sklearn
from sklearn.linear_model import LogisticRegression
import numpy as np

#prepare data
x=np.array([[1],[2],[3],[4],[5],[6]])
y=np.array([0,0,0,1,1,1])

#Create model
model=LogisticRegression()

#train the model using fix()
model.fit(x,y)

#predict or test the model
hours=np.array([[3.3],[5.5]])
prediction=model.predict(hours)
probability=model.predict_proba(hours)

print("Prediction:",prediction)
print("Probability:",probability)
