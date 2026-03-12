from data_ingested import ingest_data
from pre_processing import preprocess
from train import train
from evaluation import evaluate

ACCURACY_THRESHOLD = 0.7


def run_pipeline():

    print("=" * 50)

    print("Step 1: Data Ingestion")
    ingest_data()

    print("\nStep 2: Preprocessing")
    train_data, test_data = preprocess()

    print("\nStep 3: Training")
    run_id = train(train_data)

    print("\nStep 4: Evaluation")
    accuracy = evaluate(test_data, run_id)

    print("\n" + "=" * 50)

    if accuracy >= ACCURACY_THRESHOLD:
        print("Model APPROVED for deployment")
    else:
        print("Model REJECTED")


if __name__ == "__main__":
    run_pipeline()