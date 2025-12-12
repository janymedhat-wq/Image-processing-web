import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- Step 0: Generate a synthetic image ---
img = np.zeros((256,256), dtype=np.uint8)
cv2.rectangle(img, (50,50), (200,200), 255, -1)  # white square
cv2.circle(img, (128,128), 60, 127, -1)           # gray circle

# --- Step 1: Gaussian Smoothing ---
blur = cv2.GaussianBlur(img, (5,5), 1.4)

# --- Step 2: Gradient Calculation (Sobel) ---
grad_x = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
grad_y = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
gradient_magnitude = (gradient_magnitude / gradient_magnitude.max() * 255).astype(np.uint8)

# --- Step 3: Non-Maximum Suppression (simplified for demo) ---
edges_nms = cv2.Canny(blur, 50, 150)  # Using OpenCV Canny to simplify final edge map

# --- Step 4: Plot everything like Matlab ---
plt.figure(figsize=(12,4))

plt.subplot(1,4,1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis('off')

plt.subplot(1,4,2)
plt.imshow(blur, cmap='gray')
plt.title("Gaussian Blur")
plt.axis('off')

plt.subplot(1,4,3)
plt.imshow(gradient_magnitude, cmap='gray')
plt.title("Gradient Magnitude")
plt.axis('off')

plt.subplot(1,4,4)
plt.imshow(edges_nms, cmap='gray')
plt.title("Canny Edges")
plt.axis('off')

plt.tight_layout()
plt.show()
