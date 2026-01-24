import os
import json
import pandas as pd
from PIL import Image
import io
from typing import Any, Dict, List, Optional


class Design2CodeDataset:
    INSTRUCTION_TEMPLATE = (
        "You are an expert web developer who specializes in writing HTML/CSS code based on a given screenshot. "
        "I have a screenshot of a webpage, but there is no corresponding source code available. "
        "I need your help to generate the HTML code that can reproduce the webpage based on the screenshot I provide.\n"
        "Please generate a complete, self-contained HTML file that visually matches the screenshot as closely as possible.\n"
        "Now, please give me the HTML code that reproduces the webpage below."
    )

    def __init__(
        self,
        project_path: str,
        parquet_file: str = "data/train-00000-of-00001.parquet",
        dataset_jsonl_file: Optional[str] = None,
        images_dir: Optional[str] = None,
    ):
        self.project_path = project_path
        self.results: Dict[str, str] = {}

        self.df = None
        self.parquet_path = os.path.join(project_path, parquet_file)

        if dataset_jsonl_file is not None:
            self.jsonl_path = self._resolve_path(dataset_jsonl_file)
            self.data = self._load_data_from_jsonl(self.jsonl_path, images_dir=images_dir)
            return

        if os.path.exists(self.parquet_path):
            self.df = pd.read_parquet(self.parquet_path)
            self.data = self._load_data_from_parquet()
            return

        jsonl_candidates = [
            os.path.join(project_path, "train-00000-of-00001.jsonl"),
            os.path.join(project_path, "data/train-00000-of-00001.jsonl"),
        ]
        for candidate in jsonl_candidates:
            if os.path.exists(candidate):
                self.jsonl_path = candidate
                self.data = self._load_data_from_jsonl(self.jsonl_path, images_dir=images_dir)
                return

        raise FileNotFoundError(
            "Could not find dataset file. Looked for parquet: "
            f"{self.parquet_path} and jsonl: {', '.join(jsonl_candidates)}. "
            "Provide `dataset_jsonl_file` explicitly if your dataset lives elsewhere."
        )

    @staticmethod
    def _resolve_path(path: str) -> str:
        if os.path.isabs(path):
            return path
        return os.path.abspath(path)

    @staticmethod
    def _first_str(record: Dict[str, Any], keys: List[str]) -> Optional[str]:
        for key in keys:
            value = record.get(key)
            if isinstance(value, str) and value:
                return value
        return None

    @staticmethod
    def _extract_message_content(record: Dict[str, Any], role: str) -> Optional[str]:
        messages = record.get("messages")
        if not isinstance(messages, list):
            return None

        for msg in messages:
            if not isinstance(msg, dict):
                continue
            if msg.get("role") != role:
                continue
            content = msg.get("content")
            if isinstance(content, str) and content:
                return content

        return None

    @staticmethod
    def _parse_index_from_image_value(image_value: Optional[str]) -> Optional[int]:
        if not isinstance(image_value, str) or not image_value:
            return None

        base = os.path.basename(image_value)
        stem, _ext = os.path.splitext(base)
        if stem.isdigit():
            try:
                return int(stem)
            except Exception:
                return None
        return None

    @staticmethod
    def _parse_index_from_example_id(example_id: Any) -> Optional[int]:
        if not isinstance(example_id, str):
            return None
        if not example_id.startswith("sample_"):
            return None

        suffix = example_id.split("sample_", 1)[1]
        if not suffix.isdigit():
            return None

        try:
            return int(suffix)
        except Exception:
            return None

    @staticmethod
    def _extract_image_value(record: Dict[str, Any]) -> Optional[str]:
        value = record.get("image")
        if value is None:
            value = record.get("image_path") or record.get("img")

        if value is None:
            images = record.get("images")
            if isinstance(images, list) and images:
                value = images[0]

        if isinstance(value, dict):
            for key in ("path", "file", "filename", "name"):
                maybe = value.get(key)
                if isinstance(maybe, str) and maybe:
                    return maybe
            return None

        if isinstance(value, str) and value:
            return value

        return None

    @staticmethod
    def _normalize_images_dir(jsonl_path: str, images_dir: Optional[str]) -> str:
        jsonl_dir = os.path.dirname(os.path.abspath(jsonl_path))

        if images_dir is not None:
            if os.path.isabs(images_dir):
                return images_dir
            return os.path.abspath(images_dir)

        candidate = os.path.join(jsonl_dir, "design2code_images")
        return candidate

    @staticmethod
    def _resolve_image_path(image_value: str, jsonl_path: str, images_dir: str) -> str:
        if os.path.isabs(image_value):
            return image_value

        # If the JSONL already includes the `design2code_images/...` prefix, resolve from the JSONL directory.
        if image_value.startswith("design2code_images/") or image_value.startswith("design2code_images\\"):
            return os.path.join(os.path.dirname(os.path.abspath(jsonl_path)), image_value)

        return os.path.join(images_dir, image_value)

    def _load_data_from_parquet(self) -> List[Dict[str, Any]]:
        if self.df is None:
            raise ValueError("Dataset is not loaded from parquet; `df` is None.")

        data: List[Dict[str, Any]] = []
        for idx in range(len(self.df)):
            row = self.df.iloc[idx]
            data.append(
                {
                    "example_id": f"sample_{idx:04d}",
                    "index": idx,
                    "image_bytes": row["image"]["bytes"],
                    "reference_html": row["text"],
                    "prompt": self.INSTRUCTION_TEMPLATE,
                }
            )
        return data

    def _load_data_from_jsonl(self, jsonl_path: str, images_dir: Optional[str]) -> List[Dict[str, Any]]:
        resolved_images_dir = self._normalize_images_dir(jsonl_path, images_dir=images_dir)

        items_by_index: Dict[int, Dict[str, Any]] = {}

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue

                record = json.loads(line)

                image_value = self._extract_image_value(record)

                raw_index = record.get("index")
                if raw_index is None:
                    raw_index = self._parse_index_from_example_id(record.get("example_id"))
                if raw_index is None:
                    raw_index = self._parse_index_from_image_value(image_value)
                if raw_index is None:
                    raw_index = line_no

                try:
                    idx = int(raw_index)
                except Exception:
                    idx = line_no

                if idx in items_by_index:
                    raise ValueError(f"Duplicate index {idx} found in {jsonl_path}")

                example_id = record.get("example_id")
                if not isinstance(example_id, str) or not example_id:
                    example_id = f"sample_{idx:04d}"

                reference_html = self._first_str(
                    record,
                    [
                        "reference_html",
                        "text",
                        "html",
                        "answer",
                        "target",
                    ],
                )
                if reference_html is None:
                    reference_html = self._extract_message_content(record, role="assistant")

                if reference_html is None:
                    raise ValueError(
                        f"Missing reference HTML for index {idx} in {jsonl_path}. "
                        "Expected one of: reference_html, text, html, answer, target, or messages[].content (role=assistant)."
                    )

                prompt = record.get("prompt")
                if not isinstance(prompt, str) or not prompt:
                    prompt = self._extract_message_content(record, role="user")
                if not isinstance(prompt, str) or not prompt:
                    prompt = self.INSTRUCTION_TEMPLATE

                image_path = None
                if image_value is not None:
                    image_path = self._resolve_image_path(
                        image_value, jsonl_path=jsonl_path, images_dir=resolved_images_dir
                    )

                items_by_index[idx] = {
                    "example_id": example_id,
                    "index": idx,
                    "image_path": image_path,
                    "reference_html": reference_html,
                    "prompt": prompt,
                }

        if not items_by_index:
            return []

        max_index = max(items_by_index.keys())
        data: List[Dict[str, Any]] = []
        for idx in range(max_index + 1):
            if idx not in items_by_index:
                raise ValueError(f"Missing index {idx} in {jsonl_path}; indices must be contiguous starting at 0")
            data.append(items_by_index[idx])

        return data

    def get_image(self, idx: int) -> Image.Image:
        item = self.data[idx]

        img_bytes = item.get("image_bytes")
        if img_bytes is not None:
            return Image.open(io.BytesIO(img_bytes))

        img_path = item.get("image_path")
        if isinstance(img_path, str) and img_path:
            return Image.open(img_path)

        raise ValueError(
            "No image available for this dataset item. Expected 'image_bytes' (parquet) or 'image_path' (jsonl+images)."
        )

    def save_image(self, idx: int, output_path: str) -> str:
        image = self.get_image(idx)
        image.save(output_path)
        return output_path

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.data[idx].copy()
        item.pop("image_bytes", None)
        item.pop("image_path", None)
        return item

    def __iter__(self):
        for idx in range(len(self.data)):
            yield self[idx]

    def get_image_bytes(self, idx: int) -> bytes:
        item = self.data[idx]

        img_bytes = item.get("image_bytes")
        if img_bytes is not None:
            return img_bytes

        img_path = item.get("image_path")
        if isinstance(img_path, str) and img_path:
            with open(img_path, "rb") as f:
                return f.read()

        raise ValueError(
            "No image bytes available for this dataset item. Expected 'image_bytes' (parquet) or 'image_path' (jsonl+images)."
        )

    def save_result(self, example_id: str, response: str):
        self.results[example_id] = response

    def export_results(self, output_path: str):
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            for item in self.data:
                example_id = item["example_id"]
                if example_id in self.results:
                    record = {
                        "example_id": example_id,
                        "index": item["index"],
                        "response": self.results[example_id],
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"Exported {len(self.results)} results to {output_path}")

    def load_existing_results(self, results_path: str):
        if os.path.exists(results_path):
            with open(results_path, "r", encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    self.results[record["example_id"]] = record["response"]
            print(f"Loaded {len(self.results)} existing results")

    def get_remaining_items(self) -> List[Dict[str, Any]]:
        return [
            self[idx]
            for idx in range(len(self.data))
            if self.data[idx]["example_id"] not in self.results
        ]


if __name__ == "__main__":
    dataset = Design2CodeDataset(project_path="..")

    print(f"Total samples: {len(dataset)}")

    item = dataset[0]
    print("\nExample item:")
    print(f"  ID: {item['example_id']}")
    print(f"  Index: {item['index']}")
    print(f"  Prompt: {item['prompt'][:100]}...")
    print(f"  Reference HTML length: {len(dataset.data[0]['reference_html'])} chars")

    image = dataset.get_image(0)
    print(f"  Image size: {image.size}")
