# %%
import sys
from IPython.display import display
import pip

print("Python is working!")
print("Python version:", sys.version)
print("Python location:", sys.executable)

# %%
import subprocess

subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "numpy",
    "matplotlib",
    "pillow",
    "opencv-python",
])

# %%
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2

print("NumPy version:", np.__version__)
print("Matplotlib version:", plt.matplotlib.__version__)
print("Pillow version:", Image.__version__ if hasattr(Image, "__version__") else "Installed")
print("OpenCV version:", cv2.__version__)

print("\nAll libraries imported successfully!")

# %%
from pathlib import Path

# Create project directories
folders = [
    "images/input",
    "images/output",
    "src",
    "report"
]

for folder in folders:
    Path(folder).mkdir(parents=True, exist_ok=True)

print("Project folders created successfully!")

# Display project structure
for folder in folders:
    print("✓", folder)

# %%
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Image path
image_path = "images/input/original.png"

# Load image in grayscale
original_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# Check whether image loaded successfully
if original_image is None:
    raise FileNotFoundError("Image not found. Check the image path.")

# Display image information
print("Image loaded successfully!")
print("Image dimensions:", original_image.shape)
print("Minimum pixel intensity:", original_image.min())
print("Maximum pixel intensity:", original_image.max())
print("Data type:", original_image.dtype)

# Display original image
plt.figure(figsize=(6, 5))
plt.imshow(original_image, cmap="gray", vmin=0, vmax=255)
plt.title("Original Grayscale Image")
plt.axis("off")
plt.show()

# %%
# Resize image while preserving aspect ratio
height, width = original_image.shape

new_width = 512
new_height = int(height * new_width / width)

original_image = cv2.resize(
    original_image,
    (new_width, new_height),
    interpolation=cv2.INTER_AREA
)

# Save resized image
cv2.imwrite("images/input/original.png", original_image)

print("Resized image successfully!")
print("New dimensions:", original_image.shape)

# Display image and histogram
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.imshow(original_image, cmap="gray", vmin=0, vmax=255)
plt.title("Resized Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.hist(original_image.ravel(), bins=256, range=(0, 256))
plt.title("Grayscale Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# %%
# Step 9: Noise Generation

# Use a fixed seed for reproducible experiments
rng = np.random.default_rng(42)

# Convert original image to float for calculations
image_float = original_image.astype(np.float64)

# 1. Gaussian Noise
mean = 0
sigma = 20

gaussian_noise = rng.normal(
    mean, sigma, original_image.shape
)

gaussian_noisy = np.clip(
    image_float + gaussian_noise, 0, 255
).astype(np.uint8)


# 2. Salt-and-Pepper Noise
noise_amount = 0.05

salt_pepper_noisy = original_image.copy()

random_values = rng.random(original_image.shape)

salt_pepper_noisy[random_values < noise_amount / 2] = 0

salt_pepper_noisy[
    (random_values >= noise_amount / 2) &
    (random_values < noise_amount)
] = 255


# Display results
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(original_image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(gaussian_noisy, cmap="gray")
plt.title("Gaussian Noise (σ = 20)")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(salt_pepper_noisy, cmap="gray")
plt.title("Salt-and-Pepper Noise (5%)")
plt.axis("off")

plt.tight_layout()
plt.show()


# Save noisy images
cv2.imwrite(
    "images/output/gaussian_noisy.png",
    gaussian_noisy
)

cv2.imwrite(
    "images/output/salt_pepper_noisy.png",
    salt_pepper_noisy
)

print("Both noisy images generated and saved successfully!")

# %%
# Step 10: Restoration Filter Implementations

from numpy.lib.stride_tricks import sliding_window_view

# Function to create neighbourhood windows
def get_windows(image, kernel_size=3):
    pad = kernel_size // 2

    padded = np.pad(
        image.astype(np.float64),
        pad,
        mode="reflect"
    )

    windows = sliding_window_view(
        padded,
        (kernel_size, kernel_size)
    )

    return windows


# 1. Arithmetic Mean Filter
def arithmetic_mean_filter(image, kernel_size=3):

    windows = get_windows(image, kernel_size)

    filtered = np.mean(
        windows,
        axis=(-2, -1)
    )

    return np.clip(filtered, 0, 255).astype(np.uint8)


# 2. Geometric Mean Filter
def geometric_mean_filter(image, kernel_size=3):

    windows = get_windows(image, kernel_size)

    zero_mask = np.any(windows == 0, axis=(-2, -1))

    log_values = np.log(
        np.maximum(windows, 1e-10)
    )

    filtered = np.exp(
        np.mean(log_values, axis=(-2, -1))
    )

    filtered[zero_mask] = 0

    return np.clip(filtered, 0, 255).astype(np.uint8)


# 3. Median Filter
def median_filter_manual(image, kernel_size=3):

    windows = get_windows(image, kernel_size)

    sorted_windows = np.sort(
        windows,
        axis=-1
    )

    # Flatten each neighbourhood and sort its values
    sorted_windows = np.sort(
        sorted_windows.reshape(
            image.shape[0],
            image.shape[1],
            -1
        ),
        axis=-1
    )

    middle_index = (kernel_size * kernel_size) // 2

    filtered = sorted_windows[:, :, middle_index]

    return np.clip(filtered, 0, 255).astype(np.uint8)


# Apply filters to Gaussian noisy image
gaussian_mean = arithmetic_mean_filter(gaussian_noisy)
gaussian_geometric = geometric_mean_filter(gaussian_noisy)
gaussian_median = median_filter_manual(gaussian_noisy)


# Apply filters to Salt-and-Pepper noisy image
sp_mean = arithmetic_mean_filter(salt_pepper_noisy)
sp_geometric = geometric_mean_filter(salt_pepper_noisy)
sp_median = median_filter_manual(salt_pepper_noisy)


print("Arithmetic Mean Filter completed!")
print("Geometric Mean Filter completed!")
print("Median Filter completed!")

# %%
# Compare restoration results

fig, axes = plt.subplots(2, 4, figsize=(16, 9))

# Gaussian noise results
gaussian_results = [
    (gaussian_noisy, "Gaussian Noisy"),
    (gaussian_mean, "Arithmetic Mean"),
    (gaussian_geometric, "Geometric Mean"),
    (gaussian_median, "Median")
]

# Salt-and-Pepper results
sp_results = [
    (salt_pepper_noisy, "Salt-and-Pepper Noisy"),
    (sp_mean, "Arithmetic Mean"),
    (sp_geometric, "Geometric Mean"),
    (sp_median, "Median")
]

for i, (image, title) in enumerate(gaussian_results):
    axes[0, i].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0, i].set_title(title)
    axes[0, i].axis("off")

for i, (image, title) in enumerate(sp_results):
    axes[1, i].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[1, i].set_title(title)
    axes[1, i].axis("off")

axes[0, 0].set_ylabel("Gaussian Noise", fontsize=12)
axes[1, 0].set_ylabel("Salt-and-Pepper", fontsize=12)

plt.tight_layout()
plt.show()

# %%
# Step 11: Adaptive Local Noise Reduction Filter

def adaptive_local_noise_reduction(image, noise_variance, kernel_size=3):

    # Convert image to float
    image_float = image.astype(np.float64)

    # Get local neighbourhoods
    windows = get_windows(image_float, kernel_size)

    # Calculate local mean
    local_mean = np.mean(windows, axis=(-2, -1))

    # Calculate local variance
    local_variance = np.var(windows, axis=(-2, -1))

    # Avoid division by zero
    local_variance = np.maximum(local_variance, 1e-10)

    # Calculate adaptive adjustment factor
    factor = noise_variance / local_variance

    # Limit the factor between 0 and 1
    factor = np.clip(factor, 0, 1)

    # Estimate restored image
    restored = image_float - factor * (image_float - local_mean)

    return np.clip(restored, 0, 255).astype(np.uint8)


# Estimate noise variance from the actual generated noise
gaussian_noise_variance = np.var(
    gaussian_noisy.astype(np.float64) -
    original_image.astype(np.float64)
)

sp_noise_variance = np.var(
    salt_pepper_noisy.astype(np.float64) -
    original_image.astype(np.float64)
)


# Apply adaptive filter to both noisy images
gaussian_adaptive = adaptive_local_noise_reduction(
    gaussian_noisy,
    gaussian_noise_variance
)

sp_adaptive = adaptive_local_noise_reduction(
    salt_pepper_noisy,
    sp_noise_variance
)


print("Adaptive Local Noise Reduction completed!")

print("Gaussian noise variance:", gaussian_noise_variance)
print("Salt-and-Pepper noise variance:", sp_noise_variance)

# %%
# Compare all four restoration filters

fig, axes = plt.subplots(2, 5, figsize=(18, 8))

gaussian_results = [
    (gaussian_noisy, "Noisy"),
    (gaussian_mean, "Arithmetic Mean"),
    (gaussian_geometric, "Geometric Mean"),
    (gaussian_median, "Median"),
    (gaussian_adaptive, "Adaptive Local")
]

sp_results = [
    (salt_pepper_noisy, "Noisy"),
    (sp_mean, "Arithmetic Mean"),
    (sp_geometric, "Geometric Mean"),
    (sp_median, "Median"),
    (sp_adaptive, "Adaptive Local")
]

for i, (img, title) in enumerate(gaussian_results):
    axes[0, i].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0, i].set_title(title)
    axes[0, i].axis("off")

for i, (img, title) in enumerate(sp_results):
    axes[1, i].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[1, i].set_title(title)
    axes[1, i].axis("off")

axes[0, 0].set_ylabel("Gaussian Noise", fontsize=11)
axes[1, 0].set_ylabel("Salt-and-Pepper", fontsize=11)

plt.tight_layout()
plt.show()

# %%
# Step 12: MSE and PSNR Implementation

def calculate_mse(original, restored):

    original = original.astype(np.float64)
    restored = restored.astype(np.float64)

    mse = np.mean((original - restored) ** 2)

    return mse


def calculate_psnr(original, restored):

    mse = calculate_mse(original, restored)

    if mse == 0:
        return float("inf")

    max_pixel = 255.0

    psnr = 10 * np.log10((max_pixel ** 2) / mse)

    return psnr


print("MSE and PSNR functions implemented successfully!")

# %%
import pandas as pd

# Store all restoration results
results = {
    "Gaussian Noise": {
        "Noisy Image": gaussian_noisy,
        "Arithmetic Mean": gaussian_mean,
        "Geometric Mean": gaussian_geometric,
        "Median": gaussian_median,
        "Adaptive Local": gaussian_adaptive
    },

    "Salt-and-Pepper Noise": {
        "Noisy Image": salt_pepper_noisy,
        "Arithmetic Mean": sp_mean,
        "Geometric Mean": sp_geometric,
        "Median": sp_median,
        "Adaptive Local": sp_adaptive
    }
}

# Calculate performance metrics
evaluation = []

for noise_type, filters in results.items():

    for filter_name, restored_image in filters.items():

        mse = calculate_mse(original_image, restored_image)
        psnr = calculate_psnr(original_image, restored_image)

        evaluation.append({
            "Noise Type": noise_type,
            "Filter": filter_name,
            "MSE": mse,
            "PSNR (dB)": psnr
        })

# Create comparison table
evaluation_df = pd.DataFrame(evaluation)

print("IMAGE RESTORATION PERFORMANCE COMPARISON")
display(evaluation_df.round(2))

# %%


# %%
import pandas as pd

print("Pandas version:", pd.__version__)
print("Pandas installed successfully!")

# %%
# Step 12: MSE and PSNR Implementation

def calculate_mse(original, restored):

    original = original.astype(np.float64)
    restored = restored.astype(np.float64)

    mse = np.mean((original - restored) ** 2)

    return mse


def calculate_psnr(original, restored):

    mse = calculate_mse(original, restored)

    if mse == 0:
        return float("inf")

    max_pixel = 255.0

    psnr = 10 * np.log10((max_pixel ** 2) / mse)

    return psnr


print("MSE and PSNR functions implemented successfully!")

# %%
import pandas as pd

# Store all restoration results
results = {
    "Gaussian Noise": {
        "Noisy Image": gaussian_noisy,
        "Arithmetic Mean": gaussian_mean,
        "Geometric Mean": gaussian_geometric,
        "Median": gaussian_median,
        "Adaptive Local": gaussian_adaptive
    },

    "Salt-and-Pepper Noise": {
        "Noisy Image": salt_pepper_noisy,
        "Arithmetic Mean": sp_mean,
        "Geometric Mean": sp_geometric,
        "Median": sp_median,
        "Adaptive Local": sp_adaptive
    }
}

# Calculate performance metrics
evaluation = []

for noise_type, filters in results.items():

    for filter_name, restored_image in filters.items():

        mse = calculate_mse(original_image, restored_image)
        psnr = calculate_psnr(original_image, restored_image)

        evaluation.append({
            "Noise Type": noise_type,
            "Filter": filter_name,
            "MSE": mse,
            "PSNR (dB)": psnr
        })

# Create comparison table
evaluation_df = pd.DataFrame(evaluation)

print("IMAGE RESTORATION PERFORMANCE COMPARISON")
display(evaluation_df.round(2))

# %%
# Compare PSNR values

plt.figure(figsize=(12, 6))

for noise_type in evaluation_df["Noise Type"].unique():

    subset = evaluation_df[
        evaluation_df["Noise Type"] == noise_type
    ]

    plt.plot(
        subset["Filter"],
        subset["PSNR (dB)"],
        marker="o",
        linewidth=2,
        label=noise_type
    )

plt.title("PSNR Comparison of Restoration Filters")
plt.xlabel("Restoration Filter")
plt.ylabel("PSNR (dB)")
plt.xticks(rotation=20)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %%
# Step 13: Identify the best filter for each noise type

for noise_type in evaluation_df["Noise Type"].unique():

    subset = evaluation_df[
        (evaluation_df["Noise Type"] == noise_type) &
        (evaluation_df["Filter"] != "Noisy Image")
    ]

    best_result = subset.loc[
        subset["PSNR (dB)"].idxmax()
    ]

    print("\nNoise Type:", noise_type)
    print("Best Filter:", best_result["Filter"])
    print("MSE:", round(best_result["MSE"], 2))
    print("PSNR:", round(best_result["PSNR (dB)"], 2), "dB")

# %%
# Save evaluation results
evaluation_df.to_csv(
    "images/output/performance_results.csv",
    index=False
)

# Save PSNR graph
plt.figure(figsize=(12, 6))

for noise_type in evaluation_df["Noise Type"].unique():
    subset = evaluation_df[
        evaluation_df["Noise Type"] == noise_type
    ]

    plt.plot(
        subset["Filter"],
        subset["PSNR (dB)"],
        marker="o",
        label=noise_type
    )

plt.xlabel("Filter")
plt.ylabel("PSNR (dB)")
plt.title("Restoration Performance Comparison")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("images/output/psnr_comparison.png", dpi=300)
plt.show()

print("Experimental results saved successfully!")

# %%
# Step 17: Save all restoration images

import cv2
from pathlib import Path

output_folder = Path("images/output")
output_folder.mkdir(parents=True, exist_ok=True)

restored_images = {
    "gaussian_arithmetic_mean.png": gaussian_mean,
    "gaussian_geometric_mean.png": gaussian_geometric,
    "gaussian_median.png": gaussian_median,
    "gaussian_adaptive_local.png": gaussian_adaptive,

    "sp_arithmetic_mean.png": sp_mean,
    "sp_geometric_mean.png": sp_geometric,
    "sp_median.png": sp_median,
    "sp_adaptive_local.png": sp_adaptive
}

for filename, image in restored_images.items():
    cv2.imwrite(str(output_folder / filename), image)

print("All 8 restored images saved successfully!")

# %% [markdown]
# 

# %% [markdown]
# ## 5. Experimental Results and Comparative Analysis
# 
# ### 5.1 Experimental Results
# 
# The image restoration experiment was conducted using two noise models: Gaussian noise and Salt-and-Pepper noise. Four spatial filtering techniques were applied to each degraded image:
# 
# - Arithmetic Mean Filter
# - Geometric Mean Filter
# - Median Filter
# - Adaptive Local Noise Reduction Filter
# 
# The restoration performance was evaluated using Mean Squared Error (MSE) and Peak Signal-to-Noise Ratio (PSNR).
# 
# ### 5.2 Best Restoration Results
# 
# | Noise Type | Best Filter | MSE | PSNR |
# |---|---|---:|---:|
# | Gaussian | Adaptive Local | 221.15 | 24.68 dB |
# | Salt-and-Pepper | Median | 526.89 | 20.91 dB |
# 
# ### 5.3 Comparative Analysis
# 
# **Gaussian Noise:** The Adaptive Local Noise Reduction Filter achieved the best result, with an MSE of 221.15 and PSNR of 24.68 dB. It uses local mean and variance to adapt the amount of noise reduction according to image characteristics.
# 
# **Salt-and-Pepper Noise:** The Median Filter achieved the best result, with an MSE of 526.89 and PSNR of 20.91 dB. It effectively removes impulse noise by replacing each pixel with the median of its neighbourhood.
# 
# ### 5.4 Discussion
# 
# The experiment demonstrates that different noise types require different restoration techniques. Adaptive Local Noise Reduction performed best for Gaussian noise, while Median Filtering performed best for Salt-and-Pepper noise.
# 
# The results also demonstrate the importance of selecting a restoration technique based on the statistical characteristics of image degradation.
# 
# ### 5.5 Conclusion
# 
# The project successfully demonstrated image degradation, noise modeling, spatial filtering, and quantitative restoration evaluation using Python.
# 
# The experimental findings indicate that the Adaptive Local Noise Reduction Filter is the most effective among the tested filters for Gaussian noise, whereas the Median Filter is the most effective for Salt-and-Pepper noise.

# %% [markdown]
# 


