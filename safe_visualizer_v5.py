import json
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import random

def visualize_instance_colored(img_id):
    img_path = f'D:/Sagar/AI/BIM/dataset/images/{img_id}.png'
    mask_path = f'D:/Sagar/AI/BIM/dataset/instance_masks/{img_id}.png'
    metadata_path = 'D:/Sagar/AI/BIM/dataset/instance_metadata.json'

    # Load data
    img = Image.open(img_path).convert("RGB")
    mask = np.array(Image.open(mask_path))
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)[f"{img_id}.png"]

    # Target Mapping (0 is Background, Rooms start at 1)
    mapping = {
        '1': 1, '2': 1, '3': 1, '10': 1, # Room -> 1
        '4': 2, '7': 2,                 # Wall -> 2
        '8': 3,                         # Door -> 3
        '9': 4,                         # Window -> 4
        '5': 5, '6': 5                  # Miscellaneous -> 5
    }
    class_names = {1: "Room", 2: "Wall", 3: "Door", 4: "Win", 5: "Misc"}
    instance_counters = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    
    color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    labels_to_draw = []

    def get_random_color():
        return [random.randint(50, 255), random.randint(50, 255), random.randint(50, 255)]

    for inst_id_str, orig_class in metadata.items():
        inst_id = int(inst_id_str)
        target_class = mapping.get(str(orig_class), 0)
        
        if target_class > 0:
            inst_pixels = (mask == inst_id)
            if not np.any(inst_pixels): continue

            if target_class == 2: # WALL
                color_mask[inst_pixels] = [0, 255, 0] # Green
            else: 
                instance_counters[target_class] += 1
                color = get_random_color()
                # Contrast check
                while abs(color[1] - 255) < 50 and color[0] < 100:
                    color = get_random_color()
                
                color_mask[inst_pixels] = color
                coords = np.argwhere(inst_pixels)
                y_c, x_c = coords.mean(axis=0)
                
                labels_to_draw.append({
                    'text': f"{class_names[target_class]}{instance_counters[target_class]}",
                    'pos': (x_c, y_c)
                })

    img_np = np.array(img)
    overlay = img_np.copy()
    mask_indices = np.any(color_mask > 0, axis=-1)
    overlay[mask_indices] = (img_np[mask_indices] * 0.4 + color_mask[mask_indices] * 0.6).astype(np.uint8)
    
    plt.figure(figsize=(16, 16))
    plt.imshow(overlay)
    for label in labels_to_draw:
        plt.text(label['pos'][0], label['pos'][1], label['text'], 
                 color='white', fontsize=10, fontweight='bold', ha='center', va='center',
                 bbox=dict(facecolor='black', alpha=0.8, edgecolor='white', boxstyle='round,pad=0.3'))

    plt.title(f"Corrected 6-Class Visualization (0=Background): {img_id}", fontsize=18)
    plt.axis('off')
    plt.savefig('instance_specific_viz_final.png', bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Generated final visualization. Background (0) is now separate from Room (1).")

if __name__ == "__main__":
    visualize_instance_colored('fp_0001')
