# 🔍 CLIP Multimodal Image Search API

A deep learning–powered **multimodal search system** that allows users to retrieve images using either an **image input** or a **natural language query**.

This project uses OpenAI’s **CLIP (Contrastive Language–Image Pretraining)** model to bridge the gap between visual and textual understanding.

---

## 🚀 Key Features

* 🔹 Image-to-Image search (find visually similar images)
* 🔹 Text-to-Image search (search using natural language)
* 🔹 Semantic understanding (e.g., *"formal handbag"*, *"green purse"*)
* 🔹 FastAPI backend with interactive Swagger UI
* 🔹 Automatic result visualization (query + top matches)
* 🔹 Static output hosting for easy sharing

---

## 🧠 How It Works

* CLIP encodes both **images and text** into a shared embedding space
* Similarity is computed using **cosine similarity**
* The system retrieves the **top-K most relevant images**

👉 Unlike traditional image similarity models, this system understands **meaning**, not just visual patterns.

---

## 📸 Example Queries

Try queries like:

* `green handbag`
![Green Handbag Results](assets/green_handbag.png)

* `evening clutch bag`
![Evening Clutch Bag Results](assets/evening_clutch_bag.png)

---

## 🖼️ Example Output

The API returns:

* Top matching images
* Similarity scores
* A generated visualization image

```
{
  "query": "formal handbag",
  "result_image_url": "http://127.0.0.1:8000/outputs/result.png"
}
```

---
## 📡 API Interface (Swagger UI)

Interactive API documentation for testing endpoints:

![Swagger UI](assets/swagger.png)

## 🛠️ Tech Stack

* Python
* PyTorch
* HuggingFace Transformers (CLIP)
* FastAPI
* NumPy
* PIL

---

## 📁 Project Structure

```
clip_search/
│── app.py
│── requirements.txt
│── data/
│── outputs/
│── src/
│   ├── model.py
│   ├── search.py
│   ├── utils.py
│   └── visualize.py
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```
git clone https://github.com/YOUR_USERNAME/clip_multimodal_search_api.git
cd clip_multimodal_search_api
```

### 2. Create virtual environment

```
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

### 4. Run the server

```
uvicorn app:app --reload
```

### 5. Open API docs

```
http://127.0.0.1:8000/docs
```

---

## 🔗 API Endpoints

### 📌 Image Search

```
POST /search-image
```

Upload an image → returns similar images

---

### 📌 Text Search

```
POST /search-text
```

Input a query → returns semantically relevant images

---

## ⚠️ Notes

* Performance depends on dataset size and diversity
* CLIP retrieves **semantically similar** results, not exact matches
* Better queries → better results

---

## 🎯 Use Cases

* E-commerce product search
* Visual recommendation systems
* Content-based image retrieval
* AI-powered search engines

---

## 📌 Future Improvements

* Larger dataset support
* FAISS for faster retrieval
* Fine-tuning for domain-specific tasks
* Frontend UI (React / Streamlit)

---

## 👨‍💻 Author

Machine Learning Engineer specializing in:

* Computer Vision
* Deep Learning
* Production-ready APIs

---

## ⭐ If you find this useful, consider starring the repo!
