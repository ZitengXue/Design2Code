import os
import json
import pandas as pd
from PIL import Image
import io
from typing import Dict, List, Optional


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
        parquet_file: str = "data/train-00000-of-00001.parquet"
    ):
        self.project_path = project_path
        self.parquet_path = os.path.join(project_path, parquet_file)
        
        self.df = pd.read_parquet(self.parquet_path)
        self.data = self._load_data()
        self.results: Dict[str, str] = {}
        
    def _load_data(self) -> List[Dict]:
        data = []
        for idx in range(len(self.df)):
            row = self.df.iloc[idx]
            data.append({
                "example_id": f"sample_{idx:04d}",
                "index": idx,
                "image_bytes": row['image']['bytes'],
                "reference_html": row['text'],
                "prompt": self.INSTRUCTION_TEMPLATE
            })
        return data
    
    def get_image(self, idx: int) -> Image.Image:
        img_bytes = self.data[idx]['image_bytes']
        return Image.open(io.BytesIO(img_bytes))
    
    def save_image(self, idx: int, output_path: str) -> str:
        image = self.get_image(idx)
        image.save(output_path)
        return output_path
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx].copy()
        item.pop('image_bytes', None)
        return item
    
    def __iter__(self):
        for idx in range(len(self.data)):
            yield self[idx]
    
    def get_image_bytes(self, idx: int) -> bytes:
        return self.data[idx]['image_bytes']
    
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
                        "response": self.results[example_id]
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
    
    def get_remaining_items(self) -> List[Dict]:
        return [self[idx] for idx in range(len(self.data)) if self.data[idx]["example_id"] not in self.results]


if __name__ == "__main__":
    dataset = Design2CodeDataset(
        project_path=".."
    )
    
    print(f"Total samples: {len(dataset)}")
    
    item = dataset[0]
    print(f"\nExample item:")
    print(f"  ID: {item['example_id']}")
    print(f"  Index: {item['index']}")
    print(f"  Prompt: {item['prompt'][:100]}...")
    print(f"  Reference HTML length: {len(dataset.data[0]['reference_html'])} chars")
    
    image = dataset.get_image(0)
    print(f"  Image size: {image.size}")
