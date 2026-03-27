import base64
from pathlib import Path

def image_to_base64_url(image_path: str) -> str:
    """将本地图片转为 data:image;base64 格式"""
    path = Path(image_path).resolve()
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    
    # 自动检测图片格式
    suffix = path.suffix.lower().replace(".", "")
    mime_type = f"image/{suffix if suffix in ['jpg', 'jpeg', 'png', 'webp'] else 'jpeg'}"
    
    return f"data:{mime_type};base64,{encoded}"
