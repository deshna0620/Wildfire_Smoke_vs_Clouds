import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Model

def get_gradcam(model, img_array, layer_name=None):
    """
    Generate Grad-CAM heatmap for a given image and model.
    
    Args:
        model: trained Keras model
        img_array: preprocessed input image (1, H, W, 3)
        layer_name: last conv layer name (default: auto-detect)
    
    Returns:
        heatmap: numpy array (H, W) scaled 0–255
    """
    if layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                layer_name = layer.name
                break

    grad_model = Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    heatmap = np.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-10

    heatmap = cv2.resize(heatmap.numpy(), (img_array.shape[2], img_array.shape[1]))
    heatmap = np.uint8(255 * heatmap)

    return heatmap

def overlay_gradcam(heatmap, original_img, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """
    Overlay Grad-CAM heatmap on the original image.
    """
    heatmap_colored = cv2.applyColorMap(heatmap, colormap)
    overlay = cv2.addWeighted(original_img, 1 - alpha, heatmap_colored, alpha, 0)
    return overlay