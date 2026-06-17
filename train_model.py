
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("AQI.csv")

df = df.drop(columns=["PM10","NH3","Toluene","Xylene","Date"])
df = df.dropna(subset=["AQI_Bucket"])

for col in ["PM2.5","NO","NO2","NOx","CO","SO2","O3","Benzene","AQI"]:
    df[col] = df[col].fillna(df[col].median())

df = df.drop_duplicates()

X = df.drop(columns=["AQI_Bucket"])
y = df["AQI_Bucket"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

transformer = ColumnTransformer([
    ("city", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["City"]),
    ("num", StandardScaler(), ["PM2.5","NO","NO2","NOx","CO","SO2","O3","Benzene","AQI"])
])

model = Pipeline([
    ("transformer", transformer),
    ("knn", KNeighborsClassifier())
])

model.fit(X_train,y_train)

joblib.dump(model,"aqi_model.pkl")

print("Model saved as aqi_model.pkl")
