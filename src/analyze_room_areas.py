import json
import os
import numpy as np
from PIL import Image

def analyze():
    base_dir = '/mnt/deeprecall/vllm_test/test/line_encoder/dataset'
    mask_dir = os.path.join(base_dir, 'instance_masks')
    metadata_path = os.path.join(base_dir, 'instance_metadata.json')
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
        
    kitchen_areas = []
    bathroom_areas = []
    
    # Analyze a subset of images to get an idea (e.g., first 100)
    count = 0
    for img_filename, instances in metadata.items():
        if count >= 100: break
        
        mask_path = os.path.join(mask_dir, img_filename)
        if not os.path.exists(mask_path): continue
        
        mask = np.array(Image.open(mask_path).resize((512, 512), resample=Image.NEAREST))
        
        for inst_id_str, orig_class in instances.items():
            inst_id = int(inst_id_str)
            area = np.sum(mask == inst_id)
            
            if str(orig_class) == '3': # Kitchen
                kitchen_areas.append(area)
            elif str(orig_class) == '4': # Bathroom
                bathroom_areas.append(area)
        
        count += 1
        
    if kitchen_areas:
        print(f"Kitchen Areas: Min={min(kitchen_areas)}, Max={max(kitchen_areas)}, Mean={np.mean(kitchen_areas):.1f}")
    if bathroom_areas:
        print(f"Bathroom Areas: Min={min(bathroom_areas)}, Max={max(bathroom_areas)}, Mean={np.mean(bathroom_areas):.1f}")

if __name__ == "__main__":
    analyze()
