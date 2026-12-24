"""Flowers102 分类器推理服务（FastAPI）。

用法：
    1. 先运行 Notebook 第 12 节生成模型包：
       outputs/checkpoints/flowers102_resnet18_package.pth
    2. 启动服务：
       uvicorn app:app --reload
    3. 打开 http://127.0.0.1:8000/docs 使用 Swagger UI 测试。
"""
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from torchvision import transforms
from torchvision.models import resnet18

MODEL_PATH = Path("./outputs/checkpoints/flowers102_resnet18_package.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# PyTorch 2.6+ 默认 weights_only=True，模型包含字符串/元组等非张量对象，需显式关闭。
package = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
class_names = package["class_names"]
image_size = package["image_size"]

model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, package["num_classes"])
model.load_state_dict(package["state_dict"])
model.to(DEVICE).eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(image_size),
    transforms.ToTensor(),
    transforms.Normalize(
        tuple(package["mean"]),
        tuple(package["std"]),
    ),
])

app = FastAPI(title="Flowers102 Classifier", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...), topk: int = 5):
    if topk < 1 or topk > len(class_names):
        raise HTTPException(status_code=400, detail="topk 超出有效范围")

    try:
        image = Image.open(file.file).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="无法读取图片") from exc

    tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
        values, indices = torch.topk(probabilities, k=topk)

    return {
        "predictions": [
            {
                "class_id": int(index),
                "class_name": class_names[int(index)],
                "probability": float(value),
            }
            for value, index in zip(values.cpu(), indices.cpu())
        ]
    }
