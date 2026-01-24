import os
import sys
import json
import shutil
import argparse
import contextlib
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import joblib
    from joblib import Parallel, delayed
except ImportError:
    joblib = None
    Parallel = None
    delayed = None
from tqdm import tqdm
import numpy as np


@contextlib.contextmanager
def tqdm_joblib(tqdm_object):
    import joblib as _joblib

    class TqdmBatchCompletionCallback(_joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = _joblib.parallel.BatchCompletionCallBack
    _joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        _joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()


def print_multi_score(multi_score):
    _, final_size_score, final_matched_text_score, final_position_score, final_text_color_score, final_clip_score = multi_score
    print()
    print("Block-Match: ", final_size_score)
    print("Text: ", final_matched_text_score)
    print("Position: ", final_position_score)
    print("Color: ", final_text_color_score)
    print("CLIP: ", final_clip_score)
    print("--------------------------------\n")


_CODE_FENCE_RE = re.compile(r"^\s*```(?:html)?\s*(.*?)\s*```\s*$", flags=re.DOTALL | re.IGNORECASE)
_SAMPLE_ID_RE = re.compile(r"sample_(\d+)$")


def _strip_code_fences(text: str) -> str:
    m = _CODE_FENCE_RE.match(text)
    if m:
        return m.group(1).strip()
    return text


def _parse_index_from_example_id(example_id: str) -> Optional[int]:
    m = _SAMPLE_ID_RE.search(example_id)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def _parse_index_from_images_field(raw: Dict[str, Any]) -> Optional[int]:
    images = raw.get("images")
    if not isinstance(images, list) or not images:
        return None

    first = images[0]
    if not isinstance(first, str) or not first:
        return None

    base = os.path.basename(first)
    stem, _ext = os.path.splitext(base)
    if stem.isdigit():
        try:
            return int(stem)
        except Exception:
            return None

    return None


def _resolve_under_project(project_path: str, maybe_path: Optional[str]) -> Optional[str]:
    if maybe_path is None:
        return None
    if os.path.isabs(maybe_path):
        return maybe_path

    # Prefer path relative to current working directory if it exists.
    if os.path.exists(maybe_path):
        return os.path.abspath(maybe_path)

    return os.path.join(project_path, maybe_path)


def _normalize_results_record(raw: Dict[str, Any], line_no: int) -> Dict[str, Any]:
    # Index
    index = raw.get("index")
    if index is None:
        for key in ("idx", "id"):
            if key in raw:
                index = raw.get(key)
                break

    if index is None:
        index = _parse_index_from_images_field(raw)

    example_id = raw.get("example_id")
    if not isinstance(example_id, str) or not example_id:
        for key in ("example", "uid"):
            value = raw.get(key)
            if isinstance(value, str) and value:
                example_id = value
                break

    if index is None and isinstance(example_id, str):
        index = _parse_index_from_example_id(example_id)

    if index is None:
        index = line_no

    try:
        index = int(index)
    except Exception as e:
        raise ValueError(f"Invalid index for record at line {line_no}: {index}") from e

    if not isinstance(example_id, str) or not example_id:
        example_id = f"sample_{index:04d}"

    # Prediction HTML
    response = None
    for key in (
        "response",
        "predict",
        "prediction",
        "pred",
        "pred_html",
        "generated_html",
        "output",
        "generated",
    ):
        value = raw.get(key)
        if isinstance(value, str) and value:
            response = value
            break

    if response is None:
        messages = raw.get("messages")
        if isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                if msg.get("role") != "assistant":
                    continue
                content = msg.get("content")
                if isinstance(content, str) and content:
                    response = content
                    break

    if response is None:
        raise ValueError(
            f"Missing predicted HTML for record {example_id} (line {line_no}). "
            "Expected one of: response, predict, prediction, pred, pred_html, generated_html, output, generated, "
            "or messages[].content (role=assistant)."
        )

    response = _strip_code_fences(response)

    # Optional reference HTML (used only if dataset is unavailable)
    reference_html = None
    for key in ("reference_html", "text", "html", "answer", "target"):
        value = raw.get(key)
        if isinstance(value, str) and value:
            reference_html = value
            break

    return {
        "example_id": example_id,
        "index": index,
        "response": response,
        "reference_html": reference_html,
    }


def prepare_evaluation_files(
    project_path: str,
    results_file: str,
    output_dir: str,
    dataset_jsonl: Optional[str] = None,
    images_dir: Optional[str] = None,
) -> Tuple[str, str, list]:
    from design2code_dataset import Design2CodeDataset

    resolved_dataset_jsonl = _resolve_under_project(project_path, dataset_jsonl)
    resolved_images_dir = _resolve_under_project(project_path, images_dir)

    dataset = None
    if resolved_dataset_jsonl is not None:
        dataset = Design2CodeDataset(
            project_path=project_path,
            dataset_jsonl_file=resolved_dataset_jsonl,
            images_dir=resolved_images_dir,
        )
    else:
        try:
            dataset = Design2CodeDataset(project_path=project_path, images_dir=resolved_images_dir)
        except (FileNotFoundError, ValueError):
            dataset = None

    reference_dir = os.path.join(output_dir, "reference")
    prediction_dir = os.path.join(output_dir, "predictions")
    os.makedirs(reference_dir, exist_ok=True)
    os.makedirs(prediction_dir, exist_ok=True)

    rick_jpg_src = os.path.join(project_path, "rick.jpg")
    if os.path.exists(rick_jpg_src):
        shutil.copy(rick_jpg_src, os.path.join(reference_dir, "rick.jpg"))
        shutil.copy(rick_jpg_src, os.path.join(prediction_dir, "rick.jpg"))

    results: Dict[str, Dict[str, Any]] = {}
    with open(results_file, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            normalized = _normalize_results_record(record, line_no=line_no)
            results[normalized["example_id"]] = normalized

    file_name_list = []

    for example_id, record in results.items():
        idx = record["index"]
        html_filename = f"{example_id}.html"

        ref_html = None
        if dataset is not None:
            if idx < 0 or idx >= len(dataset.data):
                raise ValueError(
                    f"Prediction index {idx} out of range for dataset (len={len(dataset.data)}). "
                    "Fix your results file indices or load the correct dataset_jsonl."
                )
            ref_html = dataset.data[idx]["reference_html"]
        else:
            ref_html = record.get("reference_html")

        if ref_html is None:
            raise ValueError(
                f"No reference HTML available for {example_id} (index={idx}). "
                "Provide `--dataset_jsonl` or ensure each prediction line includes `text`/`reference_html`."
            )

        ref_html_path = os.path.join(reference_dir, html_filename)
        with open(ref_html_path, "w", encoding="utf-8") as f:
            f.write(ref_html)

        pred_html = record["response"]
        pred_html_path = os.path.join(prediction_dir, html_filename)
        with open(pred_html_path, "w", encoding="utf-8") as f:
            f.write(pred_html)

        file_name_list.append(html_filename)

    return reference_dir, prediction_dir, file_name_list


def run_evaluation(
    project_path: str,
    results_file: str,
    model_name: str = "mymodel",
    output_dir: Optional[str] = None,
    n_jobs: int = 8,
    debug: bool = False,
    dataset_jsonl: Optional[str] = None,
    images_dir: Optional[str] = None,
):
    project_path = os.path.abspath(project_path)

    resolved_results_file = _resolve_under_project(project_path, results_file)
    if resolved_results_file is None:
        raise ValueError("results_file is required")
    results_file = resolved_results_file

    resolved_dataset_jsonl = _resolve_under_project(project_path, dataset_jsonl)
    resolved_images_dir = _resolve_under_project(project_path, images_dir)

    if output_dir is None:
        output_dir = os.path.join(project_path, "evaluation_output", model_name)
    else:
        output_dir = _resolve_under_project(project_path, output_dir) or output_dir

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Design2Code Evaluation Pipeline")
    print("=" * 60)
    print(f"Project Path: {project_path}")
    print(f"Results File: {results_file}")
    print(f"Model Name: {model_name}")
    print(f"Output Dir: {output_dir}")
    if resolved_dataset_jsonl is not None:
        print(f"Dataset JSONL: {resolved_dataset_jsonl}")
    if resolved_images_dir is not None:
        print(f"Images Dir: {resolved_images_dir}")
    print("=" * 60)

    print("\n[Step 1] Preparing evaluation files...")
    reference_dir, prediction_dir, file_name_list = prepare_evaluation_files(
        project_path=project_path,
        results_file=results_file,
        output_dir=output_dir,
        dataset_jsonl=resolved_dataset_jsonl,
        images_dir=resolved_images_dir,
    )
    print(f"  Reference dir: {reference_dir}")
    print(f"  Prediction dir: {prediction_dir}")
    print(f"  Total files: {len(file_name_list)}")

    print("\n[Step 2] Running visual evaluation...")

    input_lists = []
    for filename in file_name_list:
        input_pred_list = [os.path.join(prediction_dir, filename)]
        original = os.path.join(reference_dir, filename)
        input_list = [input_pred_list, original]
        input_lists.append(input_list)

    os.chdir(os.path.join(project_path, "Design2Code"))

    try:
        from Design2Code.metrics.visual_score import visual_eval_v3_multi
    except Exception as e:
        raise RuntimeError(
            "Failed to import Design2Code.metrics.visual_score. "
            "Install dependencies from requirements.txt before running evaluation."
        ) from e

    if n_jobs > 1 and Parallel is not None and delayed is not None:
        with tqdm_joblib(tqdm(total=len(input_lists))) as _:
            return_score_lists = list(
                Parallel(n_jobs=n_jobs)(
                    delayed(visual_eval_v3_multi)(input_list, debug=debug)
                    for input_list in input_lists
                )
            )
    else:
        if n_jobs > 1 and (Parallel is None or delayed is None):
            print(
                "[Warning] joblib is not installed; running evaluation sequentially. "
                "Install joblib to enable parallelism."
            )

        return_score_lists = []
        for input_list in tqdm(input_lists):
            return_score_list = visual_eval_v3_multi(input_list, debug=debug)
            return_score_lists.append(return_score_list)

    res_dict = {model_name: {}}

    for i, filename in enumerate(file_name_list):
        return_score_list = return_score_lists[i]
        if return_score_list:
            matched, final_score, multi_score = return_score_list[0]
            current_score = [final_score] + [item for item in multi_score]
            res_dict[model_name][filename] = current_score
        else:
            print(f"{filename} didn't get a score")
            res_dict[model_name][filename] = [0, 0, 0, 0, 0, 0]

    results_json_path = os.path.join(output_dir, f"results_{model_name}.json")
    with open(results_json_path, "w") as f:
        json.dump(res_dict, f, indent=4)
    print(f"\nDetailed results saved to: {results_json_path}")

    print("\n" + "=" * 60)
    print(f"Results for {model_name}:")
    print("=" * 60)

    values = list(res_dict[model_name].values())
    current_res = np.mean(np.array(values), axis=0)
    print_multi_score(current_res)

    summary = {
        "model": model_name,
        "num_samples": len(file_name_list),
        "metrics": {
            "final_score": float(current_res[0]),
            "block_match": float(current_res[1]),
            "text": float(current_res[2]),
            "position": float(current_res[3]),
            "color": float(current_res[4]),
            "clip": float(current_res[5]),
        },
    }

    summary_path = os.path.join(output_dir, f"summary_{model_name}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"Summary saved to: {summary_path}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Design2Code Evaluation Script")
    parser.add_argument(
        "--project_path",
        type=str,
        default="..",
        help="Design2Code project root directory",
    )
    parser.add_argument(
        "--results_file",
        type=str,
        required=True,
        help="Path to your model output file (JSONL format)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="mymodel",
        help="Model name for output directory naming",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for evaluation results",
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=8,
        help="Number of parallel jobs",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode",
    )
    parser.add_argument(
        "--dataset_jsonl",
        type=str,
        default=None,
        help="Optional: path to dataset JSONL (e.g. train-00000-of-00001.jsonl). "
        "If omitted, will try parquet under project_path, then fall back to train-00000-of-00001.jsonl.",
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        default=None,
        help="Optional: path to design2code_images (only needed for inference; evaluation uses HTML only).",
    )

    args = parser.parse_args()

    run_evaluation(
        project_path=args.project_path,
        results_file=args.results_file,
        model_name=args.model_name,
        output_dir=args.output_dir,
        n_jobs=args.n_jobs,
        debug=args.debug,
        dataset_jsonl=args.dataset_jsonl,
        images_dir=args.images_dir,
    )
