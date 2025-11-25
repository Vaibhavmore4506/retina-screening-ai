# backend/app/model_utils.py
import io
import os
from typing import Tuple
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import timm

def build_model(model_name='tf_efficientnet_b3_ns', n_classes=8, pretrained=True):
    # This mirrors the model builder in your repository
    backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool='avg')
    in_features = backbone.num_features
    model = torch.nn.Sequential(
        backbone,
        torch.nn.Dropout(0.4),
        torch.nn.Linear(in_features, n_classes)
    )
    return model

class RetinalPredictor:
    def __init__(self, model_path: str, device: str = None, class_names=None, model_name='tf_efficientnet_b3_ns', n_classes=8):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.model_name = model_name
        self.n_classes = n_classes

        # default class names — update if you have real labels
        self.class_names = class_names or [f"class_{i}" for i in range(self.n_classes)]

        # Build model architecture
        self.model = build_model(model_name=self.model_name, n_classes=self.n_classes, pretrained=False)
        self.model.to(self.device)

        # load checkpoint / state_dict
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)

        # handle common checkpoint formats
        if isinstance(checkpoint, dict):
            # find common keys
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                # maybe the dict is already the state_dict
                state_dict = checkpoint
            # sometimes saved state_dicts have 'module.' prefixes from DataParallel
            new_state = {}
            for k, v in state_dict.items():
                new_key = k.replace('module.', '') if k.startswith('module.') else k
                new_state[new_key] = v
            try:
                self.model.load_state_dict(new_state)
            except Exception as e:
                # attempt to load only matching keys (partial load) to get more informative error
                missing, unexpected = self.model.load_state_dict(new_state, strict=False)
                # don't fail here — keep model (but log)
                print(f"Warning: loaded checkpoint with strict=False. missing_keys={missing}, unexpected_keys={unexpected}")
        else:
            # checkpoint might be a full model object
            try:
                self.model = checkpoint.to(self.device)
            except Exception:
                # fallback: try to use checkpoint as state_dict
                raise RuntimeError("Unrecognized checkpoint format; expected dict or nn.Module")

        self.model.eval()

        # Preprocessing - replace with whatever you used during training if different
        self.transform = transforms.Compose([
            transforms.Resize((300, 300)),   # EfficientNet B3 common sizes: 300
            transforms.CenterCrop((300, 300)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def preprocess(self, image_bytes: bytes) -> torch.Tensor:
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        tensor = self.transform(image)
        return tensor.unsqueeze(0).to(self.device)

    def predict(self, image_bytes: bytes) -> Tuple[str, float, dict]:
        x = self.preprocess(image_bytes)
        with torch.no_grad():
            out = self.model(x)
            if isinstance(out, tuple):  # sometimes models return (logits, aux)
                out = out[0]
            probs = torch.nn.functional.softmax(out, dim=1).cpu().numpy()[0]
            class_idx = int(np.argmax(probs))
            class_name = self.class_names[class_idx] if class_idx < len(self.class_names) else f"class_{class_idx}"
            confidence = float(probs[class_idx])
            prob_map = {self.class_names[i] if i < len(self.class_names) else f"class_{i}": float(probs[i]) for i in range(len(probs))}
        return class_name, confidence, prob_map
