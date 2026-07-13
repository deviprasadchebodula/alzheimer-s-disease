import os

IMAGE_SIZE = (224, 224)
CLASS_NAMES = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']
NUM_CLASSES = len(CLASS_NAMES)

# ImageNet normalization
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Model path (expects .pth)
MODEL_DIR = os.path.join(os.getcwd(), 'model')
CBAM_MODEL_PATH = os.path.join(MODEL_DIR, 'alzheimer_hybrid_model.pth')

# Uploads
UPLOAD_FOLDER = os.path.join('static', 'uploads')
