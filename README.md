

# Near-light Color Photometric Stereo

A photometric stereo method optimized for color imaging under near-point light source conditions.

## 📖 Introduction
This project estimates surface normals and recovers depth maps by taking RGB images, light source positions, and camera parameters as input.

## 🛠 Installation & Environment

The core dependencies are listed in `requirements.txt`.

1. **Create a virtual environment** (Recommended):
   ```bash
   conda create -n myenv python=3.8
   conda activate myenv
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 📂 Data Preparation

Example data is provided in the `data/` directory. Please ensure your dataset follows this format:

```text
data/
├── image.npy           # Input image sequence (Shape: [N, H, W, C] or [N, C, H, W])
├── mask.npy            # Binary mask of the target object (Shape: [H, W])
├── led_dir.npy         # Light source direction/position vectors (Shape: [N, 3])
├── save.int            # Camera parameters
├── normal_world.npy    # (Optional) Ground truth normals in world coordinates
└── depth.npy           # (Optional) Ground truth depth map
```

## 🚀 Quick Start

Run the following command to start the project:

```bash
python demo.py
```

## ⚙️ Configuration & Customization

To adapt to different datasets or experimental requirements, you may need to manually modify key parameters in the following files:

### 1. Basic Configuration (`demo.py`)
This is the main entry point. Before running, please check:
* Data loading paths
* Number of training/testing iterations
* Output saving paths

### 2. Initial Depth Modification (`train_base_linux.py`)
If you need to adjust the **initial depth estimation**, locate the depth initialization section in `train_base_linux.py`. This setting significantly affects the convergence speed and final accuracy of the model.

### 3. Camera Scale (`handle_d.py`)
To adapt to different camera focal lengths or sensor scales, modify the **Camera Scale** parameter in `handle_d.py`. This parameter is crucial for the correct transformation of spatial coordinates.

## 📂 Project Structure

```text
.
├── data/               # Folder for example data
├── demo.py             # Main entry script
├── train_base_linux.py # Core training logic (includes initial depth settings)
├── handle_d.py         # Data processing utilities (includes camera scale adjustment)
├── requirements.txt    # List of environment dependencies
└── README.md           # Project documentation
```

---

### 💡 Tips
* After modifying parameters, it is recommended to run a small-scale test using the provided sample data in `data/` to ensure the logic is correct.
* If running in a Linux environment, ensure that `train_base_linux.py` has the necessary execution permissions.

---