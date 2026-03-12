import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score


def evaluate(test_data, run_id):

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    X_test = test_data.drop("Transported", axis=1)
    y_test = test_data["Transported"]

    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)

    with mlflow.start_run(run_id=run_id):

        mlflow.log_metric("accuracy", acc)

    print(f"Evaluation Accuracy: {acc}")

    return acc

if __name__ == "__main__":
    evaluate(None,None)