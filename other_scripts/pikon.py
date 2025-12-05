# Extract embeddings using Phikon-v2 backbone
import os

import torch
from transformers import AutoModel

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"


# Load Phikon-v2 model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

phikon_model = AutoModel.from_pretrained("owkin/phikon-v2")
phikon_model = phikon_model.to(device)
phikon_model.eval()

print(f"Phikon-v2 model loaded: {phikon_model.__class__.__name__}")
