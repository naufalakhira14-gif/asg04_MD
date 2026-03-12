import streamlit as st
import pandas as pd
import joblib

# Load model dan encoder

model = joblib.load("artifacts/model.pkl")
label_encoders = joblib.load("artifacts/label_encoders.pkl")


# Feature Engineering

def feature_engineering(df):

    df["Deck"] = df["Cabin"].apply(lambda x: x.split("/")[0])
    df["Cabin_num"] = df["Cabin"].apply(lambda x: float(x.split("/")[1]))
    df["Side"] = df["Cabin"].apply(lambda x: x.split("/")[2])

    df["Group"] = df["PassengerId"].apply(lambda x: x.split("_")[0])
    df["Group_size"] = 1
    df["Solo"] = 1

    df["FirstName"] = df["Name"].apply(lambda x: x.split(" ")[0])
    df["LastName"] = df["Name"].apply(lambda x: x.split(" ")[-1])
    df["Family_size"] = 1

    spending_cols = ["RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"]

    df["TotalSpending"] = df[spending_cols].sum(axis=1)

    df["HasSpending"] = (df["TotalSpending"] > 0).astype(int)
    df["NoSpending"] = (df["TotalSpending"] == 0).astype(int)

    for col in spending_cols:
        df[f"{col}_ratio"] = df[col] / (df["TotalSpending"] + 1)

    df["Age_group"] = pd.cut(
        df["Age"],
        bins=[0,12,18,30,50,100],
        labels=["Child","Teen","Young_Adult","Adult","Senior"]
    ).astype(str)

    df["Age_missing"] = df["Age"].isna().astype(int)
    df["CryoSleep_missing"] = df["CryoSleep"].isna().astype(int)

    return df


# Preprocessing

def preprocess_input(df):

    df = feature_engineering(df)

    categorical_features = [
        "HomePlanet","CryoSleep","Destination","VIP",
        "Deck","Side","Age_group"
    ]

    numerical_features = [
        "Age","RoomService","FoodCourt","ShoppingMall","Spa","VRDeck",
        "Cabin_num","Group_size","Solo","Family_size","TotalSpending",
        "HasSpending","NoSpending","Age_missing","CryoSleep_missing"
    ] + [col for col in df.columns if "_ratio" in col]

    for col in categorical_features:
        df[col] = df[col].fillna("Unknown")

    for col in numerical_features:
        df[col] = df[col].fillna(df[col].median())

    for col in categorical_features:
        le = label_encoders[col]
        df[col] = le.transform(df[col].astype(str))

    feature_columns = categorical_features + numerical_features

    return df[feature_columns]


# Prediction

def make_prediction(features):

    processed = preprocess_input(features)

    prediction = model.predict(processed)

    return prediction[0]


# Streamlit UI

def main():

    st.set_page_config(
        page_title="Spaceship Titanic Prediction",
        page_icon="🚀",
        layout="wide"
    )

    st.title("ASG 04 MD - Naufal Akhira - Spaceship Titanic Model Deployment🚀")
    st.write("Predict whether a passenger will be **Transported** to another dimension.")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("👤 Passenger Information")

        PassengerId = st.text_input("Passenger ID", "0001_01")

        HomePlanet = st.selectbox(
            "Home Planet",
            ["Earth","Europa","Mars"]
        )

        CryoSleep = st.selectbox(
            "CryoSleep",
            [False,True]
        )

        Cabin = st.text_input(
            "Cabin (Deck/Number/Side)",
            "B/0/P"
        )

        Destination = st.selectbox(
            "Destination",
            ["TRAPPIST-1e","PSO J318.5-22","55 Cancri e"]
        )

        VIP = st.selectbox(
            "VIP Status",
            [False,True]
        )

        Name = st.text_input(
            "Passenger Name",
            "John Doe"
        )

        Age = st.number_input("Age",0,80,30)

    with col2:

        st.subheader("💰 Spending Information")

        RoomService = st.number_input("Room Service",0,20000,0)

        FoodCourt = st.number_input("Food Court",0,20000,0)

        ShoppingMall = st.number_input("Shopping Mall",0,20000,0)

        Spa = st.number_input("Spa",0,20000,0)

        VRDeck = st.number_input("VR Deck",0,20000,0)

    st.divider()

    if st.button("🚀 Predict Passenger Status", use_container_width=True):

        data = {
            "PassengerId":[PassengerId],
            "HomePlanet":[HomePlanet],
            "CryoSleep":[CryoSleep],
            "Cabin":[Cabin],
            "Destination":[Destination],
            "Age":[Age],
            "VIP":[VIP],
            "RoomService":[RoomService],
            "FoodCourt":[FoodCourt],
            "ShoppingMall":[ShoppingMall],
            "Spa":[Spa],
            "VRDeck":[VRDeck],
            "Name":[Name]
        }

        df = pd.DataFrame(data)

        prediction = make_prediction(df)

        st.divider()

        if prediction == 1:

            st.success("✅ Passenger **Transported**")

        else:

            st.error("❌ Passenger **Not Transported**")


if __name__ == "__main__":
    main()