import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import pickle

# دریافت داده‌های آموزشی
url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
data = pd.read_csv(url)

# انتخاب چهار ویژگی
X = data[["Glucose", "BMI", "BloodPressure", "Age"]]
y = data["Outcome"]

# تقسیم داده‌ها
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ساخت مدل درخت تصمیم
model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=42)
model.fit(X_train, y_train)

# ذخیره مدل
with open("diabetes_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("مدل با موفقیت آموزش داده شد!")
print("دقت مدل:", model.score(X_test, y_test))