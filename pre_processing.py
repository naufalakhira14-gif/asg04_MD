import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib


def preprocess():

    os.makedirs("artifacts", exist_ok=True)

    df = pd.read_csv("ingested/train.csv")

    # Feature Engineering

    df["Deck"] = df["Cabin"].apply(lambda x: x.split("/")[0] if pd.notna(x) else "Unknown")
    df["Cabin_num"] = df["Cabin"].apply(lambda x: x.split("/")[1] if pd.notna(x) else -1).astype(float)
    df["Side"] = df["Cabin"].apply(lambda x: x.split("/")[2] if pd.notna(x) else "Unknown")

    df["Group"] = df["PassengerId"].apply(lambda x: x.split("_")[0])
    df["Group_size"] = df.groupby("Group")["Group"].transform("count")
    df["Solo"] = (df["Group_size"] == 1).astype(int)

    df["FirstName"] = df["Name"].apply(lambda x: x.split(" ")[0] if pd.notna(x) else "Unknown")
    df["LastName"] = df["Name"].apply(lambda x: x.split(" ")[-1] if pd.notna(x) else "Unknown")
    df["Family_size"] = df.groupby("LastName")["LastName"].transform("count")

    spending_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

    df["TotalSpending"] = df[spending_cols].sum(axis=1)
    df["HasSpending"] = (df["TotalSpending"] > 0).astype(int)
    df["NoSpending"] = (df["TotalSpending"] == 0).astype(int)

    for col in spending_cols:
        df[f"{col}_ratio"] = df[col] / (df["TotalSpending"] + 1)

    df["Age_group"] = pd.cut(
        df["Age"],
        bins=[0, 12, 18, 30, 50, 100],
        labels=["Child", "Teen", "Young_Adult", "Adult", "Senior"]
    )

    df["Age_group"] = df["Age_group"].astype(str)

    df["Age_missing"] = df["Age"].isna().astype(int)
    df["CryoSleep_missing"] = df["CryoSleep"].isna().astype(int)

    # Preprocessing

    categorical_features = [
        "HomePlanet",
        "CryoSleep",
        "Destination",
        "VIP",
        "Deck",
        "Side",
        "Age_group"
    ]

    numerical_features = [
        "Age",
        "RoomService",
        "FoodCourt",
        "ShoppingMall",
        "Spa",
        "VRDeck",
        "Cabin_num",
        "Group_size",
        "Solo",
        "Family_size",
        "TotalSpending",
        "HasSpending",
        "NoSpending",
        "Age_missing",
        "CryoSleep_missing"
    ] + [col for col in df.columns if "_ratio" in col]

    for col in categorical_features:
        df[col] = df[col].fillna("Unknown")

    for col in numerical_features:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    label_encoders = {}

    for col in categorical_features:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    joblib.dump(label_encoders, "artifacts/label_encoders.pkl")

    feature_columns = categorical_features + numerical_features

    X = df[feature_columns]
    y = df["Transported"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    train_data = pd.concat([X_train, y_train], axis=1)
    test_data = pd.concat([X_test, y_test], axis=1)

    print("Preprocessing done")

    return train_data, test_data


if __name__ == "__main__":
    preprocess()