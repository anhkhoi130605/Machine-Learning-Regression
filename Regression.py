from unittest import result

import pandas as pd
from jinja2.utils import missing
from lazypredict.preprocessing import numeric_transformer
from sklearn.ensemble import RandomForestRegressor
from ydata_profiling import ProfileReport
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OrdinalEncoder,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
data = pd.read_csv(r"D:\Data-Science+Machine-Learning\Practice-2\Student_Score\StudentScore.xls")

#profile = ProfileReport(data,title="Report student score",explorative=True)
#profile.to_file("report.html")
#print(data[["math score","reading score","writing score"]].corr())
target = "writing score"
x = data.drop(target,axis=1)
y = data[target]
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)
#pre-process
#imputer = SimpleImputer(strategy='median')
#x_train[["math score","reading score"]]=imputer.fit_transform(x_train[["math score","reading score"]])
#scaler=StandardScaler()
#x_train[["math score","reading score"]] = scaler.fit_transform(x_train[["math score","reading score"]])
num_transformer=Pipeline(steps=[
    ("imputer",SimpleImputer(missing_values=-1,strategy="median")),
    ("scaler",StandardScaler())
])

education_values=['some high school',
                   'high school',
                   'some college',
                   "associate's degree",
                   "bachelor's degree",
                   "master's degree",
                   ]

gender_values=x_train["gender"].unique()
race_ethnicity_values=x_train["race/ethnicity"].unique()
lunch_values=x_train["lunch"].unique()
test_values= x_train["test preparation course"].unique()
ord_transformer=Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("encoder",OrdinalEncoder(categories=[education_values,gender_values,lunch_values,test_values]))
])

nominal_transformer=Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("encoder",OneHotEncoder(sparse_output=False))
])
#results =nominal_transformer.fit_transform(x_train[["parental level of education","gender","lunch","test preparation course"]])

#for i,j in zip(x_train[["parental level of education","gender","lunch","test preparation course"]].values,results):
#    print("Before:{}.After:{}".format(i,j))
preprocessor=ColumnTransformer(transformers=[
    ("num_feature",num_transformer,["reading score","math score"]),
    ("ord_feature",ord_transformer,["parental level of education","gender","lunch","test preparation course"]),
    ("nom_feature",nominal_transformer,["race/ethnicity"])
])
reg =Pipeline(steps=[
    ("preprocessor",preprocessor),
    ("model",RandomForestRegressor())
])
reg.fit(x_train,y_train)
y_predict=reg.predict(x_test)
# for i,j in zip(y_predict,y_test):
#     print("Predict:{}.Actual:{}".format(i,j))
print("Mean Absolute Error:{} ".format(mean_absolute_error(y_test,y_predict)))
print("Mean Squared Error: {}".format(mean_squared_error(y_test,y_predict)))
print("R2 Score: {}".format(r2_score(y_test,y_predict)))
param = {
    "model__n_estimators":[100,200,300,400,500,600,700],
    "model__criterion":["poisson","absolute_error","squared_error","mean_absolute_error","r2_score"],
}
grid_search = GridSearchCV(estimator=reg, param_grid=param, cv=5,scoring="r2", verbose=2,n_jobs=6)
grid_search.fit(x_train,y_train)
print(grid_search.best_params_)
print(grid_search.best_score_)
print(grid_search.best_estimator_)