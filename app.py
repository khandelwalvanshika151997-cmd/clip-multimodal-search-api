from fastapi import FastAPI, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from PIL import Image
import io

from src.search import CLIPSearch
from src.visualize import create_result_image

app = FastAPI(title="Multimodal CLIP Search API")

app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

search_engine = CLIPSearch(image_folder="data")


@app.get("/")
def home():
    return {"message": "CLIP Search API running"}


# Image → Image search
@app.post("/search-image")
async def search_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    results = search_engine.search_by_image(image)
    
    output_path = create_result_image("Image Query", results)
    
    return {
        "results": results,
        "result_image_url": f"http://127.0.0.1:8000/{output_path}"
    }


# Text → Image search
@app.post("/search-text")
async def search_text(query: str = Form(...)):
    results = search_engine.search_by_text(query)
    
    output_path = create_result_image(query, results)
    
    return {
        "query": query,
        "results": results,
        "result_image_url": f"http://127.0.0.1:8000/{output_path}"
    }