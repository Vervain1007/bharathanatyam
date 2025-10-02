import os
import shutil

source_dir = 'Bharatanatyam-Mudra-Dataset'
target_dir = 'Bharatanatyam-Mudra-Dataset-10'

selected_mudras = [
    "Pataka",
    "Tripataka",
    "Ardhachandra",
    "Alapadma",
    "Katakamukha",
    "Anjali",
    "Kapota",
    "Shivalinga",
    "Pushpaputa",
    "Hamsasya"
]

if not os.path.exists(target_dir):
    os.makedirs(target_dir)

for mudra in selected_mudras:
    for folder in os.listdir(source_dir):
        if mudra.lower() in folder.lower():  # Case-insensitive match
            src = os.path.join(source_dir, folder)
            dst = os.path.join(target_dir, folder)
            if not os.path.exists(dst):
                print(f"Copying {folder}...")
                shutil.copytree(src, dst)

print("✅ Dataset prepared: Bharatanatyam-Mudra-Dataset-10")
