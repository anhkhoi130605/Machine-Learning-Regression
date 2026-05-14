import pandas as pd
dataset = pd.read_csv(r"D:\Data-Science+Machine-Learning\Practice-2\StudentScore.xls")
print(dataset["parental level of education"].unique())
print(dataset["race/ethnicity"].unique())
print(dataset["gender"].unique())
print(dataset["lunch"].unique())
print(dataset["test preparation course"].unique())