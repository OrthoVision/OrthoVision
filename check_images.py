import os
from PIL import Image

corrupted = []
for root, dirs, files in os.walk('dataset'):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            filepath = os.path.join(root, file)
            try:
                img = Image.open(filepath)
                img.verify()
            except Exception as e:
                corrupted.append((filepath, str(e)))
                print(f"CORRUPTED: {filepath} - {e}")

if not corrupted:
    print("✓ All images are valid!")
else:
    print(f"\n{len(corrupted)} corrupted image(s) found. Deleting them...")
    for filepath, _ in corrupted:
        try:
            os.remove(filepath)
            print(f"Deleted: {filepath}")
        except:
            pass
