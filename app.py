
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Titanic Analysis",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 Titanic Dataset Analysis")
st.write("Explore passenger survival and predict survival chances.")

@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    return pd.read_csv(url)

df = load_data()

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Passengers", len(df))
col2.metric("Survived", int(df["Survived"].sum()))
col3.metric(
    "Survival Rate",
    f"{df['Survived'].mean() * 100:.1f}%"
)

st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

st.subheader("Survival Analysis")

fig, ax = plt.subplots()
sns.countplot(data=df, x="Survived", hue="Sex", ax=ax)
ax.set_xticks([0, 1], ["Not Survived", "Survived"])
st.pyplot(fig)
plt.close(fig)

fig, ax = plt.subplots()
sns.countplot(data=df, x="Pclass", hue="Survived", ax=ax)
ax.set_title("Survival by Passenger Class")
st.pyplot(fig)
plt.close(fig)

st.subheader("Survival Prediction")

features = [
    "Pclass", "Sex", "Age", "SibSp",
    "Parch", "Fare", "Embarked"
]

X = df[features]
y = df["Survived"]

numeric = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical = ["Sex", "Embarked"]

preprocessor = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), numeric),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))
st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

st.write("### Enter Passenger Details")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Gender", ["male", "female"])
    age = st.slider("Age", 1, 80, 25)
    fare = st.number_input("Ticket Fare", min_value=0.0, value=30.0)

with col2:
    sibsp = st.number_input("Siblings/Spouses", 0, 8, 0)
    parch = st.number_input("Parents/Children", 0, 6, 0)
    embarked = st.selectbox("Embarked Port", ["S", "C", "Q"])

if st.button("Predict Survival"):
    passenger = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked
    }])

    prediction = model.predict(passenger)[0]
    probability = model.predict_proba(passenger)[0][1]

    if prediction == 1:
        st.success("Prediction: Passenger is likely to survive!")
    else:
        st.error("Prediction: Passenger is unlikely to survive.")

    st.write(f"Predicted survival probability: {probability:.2%}")

st.caption("Titanic Dataset | Machine Learning Project")
