import os

dataset_path = "dataset/raw/real_vs_fake/real-vs-fake/train"

print("=" * 50)
print("Train Folder")
print("=" * 50)

for item in os.listdir(dataset_path):
    print("📁", item)