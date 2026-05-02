from PIL import Image, ImageDraw, ImageFont
import os

def create_result_image(query, results, output_path="outputs/result.png"):
    os.makedirs("outputs", exist_ok=True)

    # Settings
    img_size = 200
    padding = 20
    cols = 3

    rows = (len(results) + cols - 1) // cols

    width = cols * (img_size + padding) + padding
    height = rows * (img_size + 50) + 120

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    # Title
    draw.text((padding, 10), "CLIP Multimodal Image Search", fill="black")

    # Query
    draw.text((padding, 40), f'Query: "{query}"', fill="black")

    # Load images
    x, y = padding, 80

    for i, r in enumerate(results):
        img = Image.open(r["image"]).resize((img_size, img_size))
        canvas.paste(img, (x, y))

        # Score
        draw.text((x, y + img_size + 5), f"{r['score']:.2f}", fill="black")

        x += img_size + padding

        if (i + 1) % cols == 0:
            x = padding
            y += img_size + 50

    canvas.save(output_path)
    return output_path