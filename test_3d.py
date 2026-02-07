import sys
import os
import shutil

# Test the 3D generation with a simple image
import numpy as np
import cv2

# Create a test image
test_img = np.ones((400, 400, 3), dtype=np.uint8) * 200
cv2.circle(test_img, (200, 200), 100, (255, 255, 255), -1)

# Save test image
test_path = "test_bone.png"
cv2.imwrite(test_path, test_img)

# Run generate_3d.py
output_path = "test_output.glb"
cmd = f'{sys.executable} ar/generate_3d.py --input {test_path} --output {output_path}'
print(f"Running: {cmd}")

import subprocess
result = subprocess.run(cmd.split(), capture_output=True, text=True)

print("STDOUT:")
print(result.stdout)
print("\nSTDERR:")
print(result.stderr)
print(f"\nReturn code: {result.returncode}")

# Cleanup
if os.path.exists(test_path):
    os.remove(test_path)

if os.path.exists(output_path):
    os.remove(output_path)

if os.path.isdir("debug"):
    shutil.rmtree("debug", ignore_errors=True)
