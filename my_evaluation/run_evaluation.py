import os
import sys
import json
import shutil
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from Design2Code.metrics.visual_score import visual_eval_v3_multi
from multiprocessing import Pool
import contextlib
import joblib
from joblib import Parallel, delayed
from tqdm import tqdm
import numpy as np


@contextlib.contextmanager
def tqdm_joblib(tqdm_object):
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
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


def prepare_evaluation_files(
    project_path: str,
    results_file: str,
    output_dir: str
) -> tuple:
    from design2code_dataset import Design2CodeDataset
    
    dataset = Design2CodeDataset(project_path=project_path)
    
    reference_dir = os.path.join(output_dir, "reference")
    prediction_dir = os.path.join(output_dir, "predictions")
    os.makedirs(reference_dir, exist_ok=True)
    os.makedirs(prediction_dir, exist_ok=True)
    
    rick_jpg_src = os.path.join(project_path, "rick.jpg")
    if os.path.exists(rick_jpg_src):
        shutil.copy(rick_jpg_src, os.path.join(reference_dir, "rick.jpg"))
        shutil.copy(rick_jpg_src, os.path.join(prediction_dir, "rick.jpg"))
    
    results = {}
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            results[record["example_id"]] = record
    
    file_name_list = []
    
    for example_id, record in results.items():
        idx = record["index"]
        html_filename = f"{example_id}.html"
        
        ref_html = dataset.data[idx]["reference_html"]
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
    output_dir: str = None,
    n_jobs: int = 8,
    debug: bool = False
):
    if output_dir is None:
        output_dir = os.path.join(project_path, "evaluation_output", model_name)
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("Design2Code Evaluation Pipeline")
    print("=" * 60)
    print(f"Project Path: {project_path}")
    print(f"Results File: {results_file}")
    print(f"Model Name: {model_name}")
    print(f"Output Dir: {output_dir}")
    print("=" * 60)
    
    print("\n[Step 1] Preparing evaluation files...")
    reference_dir, prediction_dir, file_name_list = prepare_evaluation_files(
        project_path=project_path,
        results_file=results_file,
        output_dir=output_dir
    )
    print(f"  Reference dir: {reference_dir}")
    print(f"  Prediction dir: {prediction_dir}")
    print(f"  Total files: {len(file_name_list)}")
    
    print("\n[Step 2] Running visual evaluation...")
    
    test_dirs = {model_name: prediction_dir}
    
    input_lists = []
    for filename in file_name_list:
        input_pred_list = [os.path.join(prediction_dir, filename)]
        original = os.path.join(reference_dir, filename)
        input_list = [input_pred_list, original]
        input_lists.append(input_list)
    
    os.chdir(os.path.join(project_path, "Design2Code"))
    
    if n_jobs > 1:
        with tqdm_joblib(tqdm(total=len(input_lists))) as progress_bar:
            return_score_lists = list(Parallel(n_jobs=n_jobs)(
                delayed(visual_eval_v3_multi)(input_list, debug=debug) 
                for input_list in input_lists
            ))
    else:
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
            "clip": float(current_res[5])
        }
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
        help="Design2Code project root directory"
    )
    parser.add_argument(
        "--results_file", 
        type=str, 
        required=True,
        help="Path to your model output file (JSONL format)"
    )
    parser.add_argument(
        "--model_name", 
        type=str, 
        default="mymodel",
        help="Model name for output directory naming"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default=None,
        help="Output directory for evaluation results"
    )
    parser.add_argument(
        "--n_jobs", 
        type=int, 
        default=8,
        help="Number of parallel jobs"
    )
    parser.add_argument(
        "--debug", 
        action="store_true",
        help="Enable debug mode"
    )
    
    args = parser.parse_args()
    
    run_evaluation(
        project_path=args.project_path,
        results_file=args.results_file,
        model_name=args.model_name,
        output_dir=args.output_dir,
        n_jobs=args.n_jobs,
        debug=args.debug
    )
