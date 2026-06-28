# ============================================
#  RoadSense — Step 1: Setup
# ============================================

import subprocess
import sys

packages = [
    "ultralytics",
    "opencv-python",
    "matplotlib",
    "plotly",
    "pillow",
    "numpy",
]

print()
print("=" * 50)
print("  RoadSense — Installing required packages")
print("=" * 50)

for pkg in packages:
    print(f"\n  Installing {pkg}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])
    print(f"  ✓ {pkg} installed")

print()
print("=" * 50)
print("  ✓ All packages installed successfully!")
print("=" * 50)
print()
