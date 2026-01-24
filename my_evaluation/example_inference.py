import sys


def main() -> None:
    """Inference entrypoint removed.

    This repository now supports evaluating Design2Code using precomputed
    prediction results (JSONL). Run `my_evaluation/run_evaluation.py` instead.
    """

    print(
        "Inference has been removed from `my_evaluation/example_inference.py`.\n\n"
        "Evaluate from an existing predictions JSONL:\n\n"
        "  python my_evaluation/run_evaluation.py \\\n"
        "    --project_path . \\\n"
        "    --results_file train-00000-of-00001.jsonl \\\n"
        "    --dataset_jsonl train-00000-of-00001.jsonl \\\n"
        "    --images_dir design2code_images \\\n"
        "    --model_name mymodel \\\n"
        "    --n_jobs 8\n"
    )
    raise SystemExit(1)


if __name__ == "__main__":
    main()
