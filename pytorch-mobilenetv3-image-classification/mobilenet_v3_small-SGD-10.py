import os
import time
import copy
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision import datasets, models, transforms

#  避免 DLL 衝突（Windows 特有）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

#  資料預處理
data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'test': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

#  讀取資料集
data_dir = '實習任務1/data'
image_datasets = {
    x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
    for x in ['train', 'test']
}
dataloaders = {
    x: torch.utils.data.DataLoader(image_datasets[x], batch_size=4, shuffle=True, num_workers=0)
    for x in ['train', 'test']
}
dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'test']}
class_names = image_datasets['train'].classes
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

#  建立模型
def create_custom_mobilenetv3(out_features, pretrained=True):
    model = models.mobilenet_v3_small(pretrained=pretrained)
    model.classifier[3] = nn.Linear(in_features=1024, out_features=out_features)
    return model

#  訓練模型
def train_model(model, criterion, optimizer, scheduler, num_epochs=10):
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}\n{"-"*10}')
        for phase in ['train', 'test']:
            model.train() if phase == 'train' else model.eval()
            running_loss, running_corrects = 0.0, 0

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'test' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

        print()

    print(f'Training complete in {(time.time() - since) // 60:.0f}m {(time.time() - since) % 60:.0f}s')
    print(f'Best test Acc: {best_acc:.4f}')
    model.load_state_dict(best_model_wts)
    return model

#  建立與訓練模型
model = create_custom_mobilenetv3(len(class_names))
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

model = train_model(model, criterion, optimizer, scheduler, num_epochs=10)

#  儲存模型
torch.save(model.state_dict(), 'model_ft.pt')

#  載入模型
model.eval()

import matplotlib.pyplot as plt
# 預測與儲存圖片
predict_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def predict_and_save(image_path, save_path):
    # 讀取圖片並轉換格式
    img = Image.open(image_path).convert('RGB')
    input_tensor = predict_transform(img).unsqueeze(0).to(device)

    # 預測類別
    with torch.no_grad():
        outputs = model(input_tensor)
        _, pred = torch.max(outputs, 1)
        predicted_class = class_names[pred.item()]

    # 使用 matplotlib 顯示圖片並加上標題（不改原圖）
    plt.figure()
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"Predicted: {predicted_class}", fontsize=12)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

#  批次處理圖片資料夾
input_dir = "實習任務1/data/predict"
output_dir = 'prediction_results'
os.makedirs(output_dir, exist_ok=True)

max_predict = 5  # 最多預測幾張圖片
image_files = sorted([
    f for f in os.listdir(input_dir)
    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
])[:max_predict]

for i, filename in enumerate(image_files):
    img_path = os.path.join(input_dir, filename)
    save_path = os.path.join(output_dir, f'prediction_{i+1}.png')
    predict_and_save(img_path, save_path)
    print(f"Saved: {save_path}")
