# RoadSense - Step 1: Setup
# Installs the packages the project needs (same list as requirements.txt).

import subprocess
import sys

packages = [
    "ultralytics",
    "opencv-python",
    "matplotlib",
    "numpy",
    "pandas",
    "streamlit",
    "mysql-connector-python",
    "requests",
    "streamlit-geolocation",
]

print("INSTALLING REQUIRED PACKAGES")

for pkg in packages:
    print(f"\nInstalling {pkg}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])
    print(f"{pkg} installed")

print("\nAll packages installed successfully!")
