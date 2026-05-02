import os
import torch
from PIL import Image
from src.model import CLIPModelWrapper

class CLIPSearch:
    def __init__(self, image_folder="data"):
        self.model = CLIPModelWrapper()
        self.image_folder = image_folder
        self.image_paths = []
        self.embeddings = []

        self._index_images()

    def _index_images(self):
        print("Indexing images...")

        for file in os.listdir(self.image_folder):
            path = os.path.join(self.image_folder, file)

            try:
                image = Image.open(path).convert("RGB")
                emb = self.model.encode_image(image)

                self.image_paths.append(path)
                self.embeddings.append(emb)
            except:
                continue

        self.embeddings = torch.cat(self.embeddings)

    def search_by_image(self, image, top_k=5):
        query_emb = self.model.encode_image(image)

        scores = (query_emb @ self.embeddings.T).squeeze()
        top_indices = scores.topk(top_k).indices.tolist()

        results = []
        for idx in top_indices:
            results.append({
                "image": self.image_paths[idx],
                "score": float(scores[idx])
            })

        return results

    def search_by_text(self, text, top_k=5):
        query_emb = self.model.encode_text(text)

        scores = (query_emb @ self.embeddings.T).squeeze()
        top_indices = scores.topk(top_k).indices.tolist()

        results = []
        for idx in top_indices:
            results.append({
                "image": self.image_paths[idx],
                "score": float(scores[idx])
            })

        return results