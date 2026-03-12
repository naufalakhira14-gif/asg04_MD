import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
import joblib


def train(train_data):

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Spaceship-Titanic")

    X_train = train_data.drop("Transported", axis=1)
    y_train = train_data["Transported"]

    with mlflow.start_run() as run:

        model = LogisticRegression(max_iter=1000)

        model.fit(X_train, y_train)

        mlflow.log_param("model_type", "LogisticRegression")

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name="spaceship_lr"
        )

        joblib.dump(model, "artifacts/model.pkl")

        print(f"Model trained. Run ID: {run.info.run_id}")

        return run.info.run_id
    
if __name__ == "__main__":
    train(None)