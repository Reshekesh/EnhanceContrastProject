from PIL import Image, ImageEnhance
import numpy as np
from pathlib import Path

# Input and output image names (same folder)
input_image = "sunset.jpg"
output_image = "enhanced_sunset.jpg"

# Check if file exists
if not Path(input_image).is_file():
    print(f"Error: {input_image} not found in the current folder!")
    exit()

# Step 1: Load image
img = Image.open(input_image).convert("RGB")

# Step 2: Convert to YCbCr and equalize luminance (gentle)
ycbcr = img.convert("YCbCr")
y, cb, cr = ycbcr.split()
y_np = np.array(y, dtype=np.uint8)

# Histogram Equalization (light version)
hist, _ = np.histogram(y_np.flatten(), bins=256, range=[0, 256])
cdf = hist.cumsum()
cdf_masked = np.ma.masked_equal(cdf, 0)
cdf_normalized = (cdf_masked - cdf_masked.min()) * 230 / (cdf_masked.max() - cdf_masked.min())  # reduce range to avoid overbright
cdf_final = np.ma.filled(cdf_normalized, 0).astype('uint8')
y_eq = cdf_final[y_np]

# Merge back and convert to RGB
y_img = Image.fromarray(y_eq, mode='L')
contrast_img = Image.merge("YCbCr", (y_img, cb, cr)).convert("RGB")

# Step 3: Subtle, natural enhancement
color_boost = ImageEnhance.Color(contrast_img).enhance(1.25)     # gentle warmth
bright_boost = ImageEnhance.Brightness(color_boost).enhance(1.05) # soft brightness
final_img = ImageEnhance.Contrast(bright_boost).enhance(1.15)     # mild contrast

# Step 4: Save and preview
final_img.save(output_image)
print(f"✅ Natural enhanced image saved as '{output_image}'")
final_img.show()
