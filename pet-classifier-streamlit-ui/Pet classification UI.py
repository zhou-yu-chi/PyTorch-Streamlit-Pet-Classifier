import os
import torch
import torch.nn as nn
import streamlit as st
from PIL import Image
from torchvision import models, transforms
import torch.nn.functional as F

# 基本設定 
st.title("🐾 寵物分類器 UI")
st.markdown("請上傳一張圖片，系統將自動辨識其類別並提供信心分數。")

# 類別名稱與建議對應表
class_names = ['cat', 'dog', 'rabbit']  
care_recommendation = {
    'cat': '建議提供貓草、跳台與玩具等，滿足貓咪的活動需求與好奇心。每日需確保貓砂清潔，並定期進行驅蟲與疫苗注射，以維護健康。',
    
    'dog': '建議每天至少帶狗狗散步兩次，提供規律運動與社交機會。注意耳朵清潔與指甲修剪，並定期洗澡、驅蟲與施打疫苗，保持良好衛生與健康狀況。',
    
    'rabbit': '應提供乾淨乾草作為主要食物，並備有蔬菜與清水。籠舍需寬敞、通風良好，讓牠能自由跳躍與活動，避免長時間關籠以防情緒壓力。'
}


# 載入模型 
@st.cache_resource
def load_model():
    model = models.mobilenet_v3_small(pretrained=False)
    model.classifier[3] = nn.Linear(1024, len(class_names))
    model.load_state_dict(torch.load('model_ft.pt', map_location='cpu'))
    model.eval()
    return model

model = load_model()

# 預處理
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

#  圖像上傳區 
uploaded_file = st.file_uploader("請選擇一張圖片", type=['jpg', 'jpeg', 'png'])

if uploaded_file:
    # 顯示圖片
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='上傳圖片預覽', use_column_width=True)

    # 預測
    input_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, 1)

    predicted_class = class_names[pred_idx.item()]
    confidence = conf.item() * 100
    st.success(f"預測類別：{predicted_class} ({confidence:.2f}%)")

    # 顯示護理建議
    recommendation = care_recommendation.get(predicted_class, "無建議")
    st.markdown(f"**🐾 護理建議：** {recommendation}")

    # 提供下載
    result_image_path = 'result_with_prediction.png'
    image.save(result_image_path)
  


