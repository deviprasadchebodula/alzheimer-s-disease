import numpy as np
import matplotlib.pyplot as plt
from lime import lime_image
import shap
from skimage.segmentation import mark_boundaries
from tensorflow.keras.preprocessing import image as keras_image
import os
import uuid

def generate_lime_explanation(model, img_array, original_path, class_index):
    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        img_array[0].astype('double'),
        model.predict,
        top_labels=1,
        hide_color=0,
        num_samples=1000
    )

    temp, mask = explanation.get_image_and_mask(
        label=class_index,
        positive_only=True,
        hide_rest=False,
        num_features=5,
        min_weight=0.0
    )

    # Save the image
    fig, ax = plt.subplots()
    ax.imshow(mark_boundaries(temp / 255.0, mask))
    ax.axis('off')
    lime_filename = f"lime_{uuid.uuid4().hex[:8]}.png"
    lime_path = os.path.join('static/uploads', lime_filename)
    plt.savefig(lime_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    return lime_path

def generate_shap_explanation(model, img_array, original_path):
    # Background can be a few black images if needed
    background = np.zeros((1, *img_array.shape[1:]))
    explainer = shap.GradientExplainer(model, background)
    shap_values = explainer.shap_values(img_array)

    # Save SHAP explanation
    shap_filename = f"shap_{uuid.uuid4().hex[:8]}.png"
    shap_path = os.path.join('static/uploads', shap_filename)

    shap.image_plot(shap_values, img_array, show=False)
    plt.savefig(shap_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    return shap_path
