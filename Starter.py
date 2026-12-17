import cv2
import numpy as np
import tensorflow as tf

# 1. Load the pre-trained CNN model
model = tf.keras.models.load_model('/content/math_solver_model.h5')

# 2. Exact class mapping (do not change the order)
class_names = ['%', '*', '+', '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '[', ']']

# 3. Basic prediction function for a single cropped character image
# Model expects: 28x28 grayscale, normalized (0.0 to 1.0), black text on white background
def predict_character(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (28, 28))
    img = (img / 255.0).reshape(1, 28, 28, 1)
    
    pred = model.predict(img, verbose=0)
    return class_names[np.argmax(pred)]

print("Model loaded and ready!")