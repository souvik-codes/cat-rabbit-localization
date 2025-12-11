import streamlit as st
import torch
from torchvision import models, transforms
import torch.nn as nn
from PIL import Image
import numpy as np
import cv2
import os

# =======================================================
#                 DEVICE & SAVE FOLDERS
# =======================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_DIR = "gradcam_saved"
os.makedirs(SAVE_DIR, exist_ok=True)


# =======================================================
#                  HYBRID CNN MODEL
# =======================================================
class HybridCNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        # ---- VGG16 BLOCK ----
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        self.vgg_feat = nn.Sequential(*list(vgg.features.children()))
        for p in self.vgg_feat.parameters():
            p.requires_grad = False
        
        # ---- ResNet BLOCK ----
        res = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.res_conv = nn.Sequential(*list(res.children())[:-2])
        for p in self.res_conv.parameters():
            p.requires_grad = False
        
        # ---- Fusion ----
        self.fusion = nn.Sequential(
            nn.Conv2d(1024, 256, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # ---- Classifier ----
        self.classifier = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        v = self.vgg_feat(x)        
        r = self.res_conv(x)        
        cat = torch.cat([v, r], 1)  
        f = self.fusion(cat)
        return self.classifier(f.view(f.size(0), -1))


# =======================================================
#                   LOAD TRAINED MODEL
# =======================================================
model = HybridCNN().to(device)
model.load_state_dict(torch.load("best_hybrid.pth", map_location=device))
model.eval()

class_names = ["cat", "rabbit"]
print("🔥 Hybrid model loaded successfully")


# =======================================================
#                    GRAD-CAM CLASS
# =======================================================
class GradCAM:
    def __init__(self, model):
        self.model = model
        self.grad = None
        self.fmap = None

        def forward_hook(module, inp, out):
            self.fmap = out
        
        def backward_hook(module, grad_in, grad_out):
            self.grad = grad_out[0]

        target_layer = model.fusion[0]
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)

    def __call__(self, input_tensor):
        img = input_tensor.unsqueeze(0).to(device)
        out = model(img)

        pred = out.argmax(dim=1)
        conf = torch.softmax(out, dim=1)[0, pred].item()

        model.zero_grad()
        out[:, pred].backward()

        fmap = self.fmap[0].detach().cpu().numpy()
        grad = self.grad[0].detach().cpu().numpy()

        weights = np.mean(grad, axis=(1, 2))
        cam = np.zeros(fmap.shape[1:], dtype=np.float32)

        for k, w in enumerate(weights):
            cam += w * fmap[k]

        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224, 224))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam, float(conf)


cam = GradCAM(model)


# =======================================================
#                 STREAMLIT UI
# =======================================================
st.title("🐱🐇 Hybrid CNN GradCAM Explainability Tool")
st.write("Upload a Cat or Rabbit image and visualize decision regions")

uploaded = st.file_uploader("Upload Image", type=["png","jpg","jpeg"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    display_img = np.array(img)
    st.image(img, caption="Uploaded Image", use_container_width=True)

    transforms_fn = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
    ])

    tensor_img = transforms_fn(img)

    # ---- Prediction ----
    with torch.no_grad():
        output = model(tensor_img.unsqueeze(0).to(device))
        pred = output.argmax(dim=1).item()
        pred_name = class_names[pred]
        conf_score = torch.softmax(output, dim=1)[0, pred].item()

    st.subheader(f"🔮 Prediction: **{pred_name.upper()}** ({conf_score*100:.1f}%)")

    # ---- GradCAM ----
    heatmap, confidence = cam(tensor_img)

    orig_np = np.array(img.resize((224,224))) / 255.0

    # ----- Very Light Overlay (visibility improved)
    overlay = (orig_np * 0.92) + (heatmap[...,None] * 0.08)
    overlay /= overlay.max()

    # Heatmap for visualization
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Binary mask + bounding box
    bin_mask = heatmap > 0.45
    ys, xs = np.where(bin_mask)

    if len(xs) > 0:
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    else:
        x1, y1, x2, y2 = 45,45,180,180

    bbox_img = (overlay.copy() * 255).astype(np.uint8)
    cv2.rectangle(bbox_img, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(bbox_img, f"{confidence*100:.1f}%",
                (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    # Soft & Hard mask
    soft_mask = orig_np * heatmap[...,None]
    hard_mask = orig_np * bin_mask[...,None]

    # Display panels
    st.write("---")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.write("🔥 GradCAM Heatmap")
        st.image(heatmap_color, use_container_width=True)

    with c2:
        st.write("🌀 Soft Mask")
        st.image(soft_mask, use_container_width=True)

    with c3:
        st.write("🎯 Hard Mask")
        st.image(hard_mask, use_container_width=True)

    with c2:
        st.write("📦 Final Overlay + Bounding Box")
        st.image(bbox_img, use_container_width=True)

    # Save GradCAM result
    save_path = os.path.join(SAVE_DIR, f"cam_{uploaded.name}")
    cv2.imwrite(save_path, cv2.cvtColor(bbox_img, cv2.COLOR_RGB2BGR))
    st.success(f"Saved results to: **{save_path}**")
