import argparse
import json

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    track_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(description="Adult Census Income ML pipeline")
    parser.add_argument("step", choices=["prepare", "train", "evaluate", "load", "all"])
    parser.add_argument(
        "--c", type=float, default=1.0, help="Logistic regression regularization"
    )
    args = parser.parse_args()
    if args.step == "load":
        print("Loaded pipeline:", list(load_model().named_steps))
        return
    X_train, X_test, y_train, y_test = prepare_data()
    if args.step in ("prepare", "all"):
        print(f"Training: {len(X_train)} | Testing: {len(X_test)}")
        print("Training class counts:", y_train.value_counts().sort_index().to_dict())
    if args.step in ("train", "all"):
        trained_model = train_model(X_train, y_train, c=args.c)
        print("Saved model:", save_model(trained_model))
    if args.step in ("evaluate", "all"):
        model = load_model()
        metrics = evaluate_model(model, X_test, y_test)
        print(json.dumps(metrics, indent=2))
    if args.step == "all":
        if not (trained_model.predict(X_test) == model.predict(X_test)).all():
            raise RuntimeError(
                "Predictions changed after saving and reloading the model"
            )
        print("PASS: saved pipeline reloads successfully")
        run_id = track_model(
            model,
            X_test,
            metrics,
            train_rows=len(X_train),
            run_name=f"cli-c-{args.c:g}",
        )
        print("MLflow run ID:", run_id)


if __name__ == "__main__":
    main()
