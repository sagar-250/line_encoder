import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

class FloorPlanPostProcessor:
    def __init__(self, img_size=(512, 512)):
        self.img_size = img_size
        # Semantic Class Mapping
        # 0: Background
        # 1: Room + Misc (Blue)
        # 2: Wall (White)
        # 3: Door (Green)
        # 4: Window (Cyan)
        # 5: Kitchen (Yellow)
        # 6: Bathroom (Magenta)
        self.colors = np.array([
            [0, 0, 0],       # 0: Background
            [0, 0, 255],     # 1: Room + Misc
            [255, 255, 255], # 2: Wall
            [0, 255, 0],     # 3: Door
            [0, 255, 255],   # 4: Window
            [255, 255, 0],   # 5: Kitchen
            [255, 0, 255]    # 6: Bathroom
        ], dtype=np.uint8)

    def remove_semantic_islands(self, semantic_mask, min_area=1200):
        cleaned_mask = semantic_mask.copy()
        INVALID_FLAG = 255
        classes = np.unique(semantic_mask)
        protected_classes = [2, 3, 4]
        for cls in classes:
            if cls == 0 or cls in protected_classes: 
                continue
            class_binary = (semantic_mask == cls).astype(np.uint8)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(class_binary, connectivity=8)
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area < min_area:
                    cleaned_mask[labels == i] = INVALID_FLAG

        invalid_mask = (cleaned_mask == INVALID_FLAG)
        if np.any(invalid_mask):
            # User rule: "in denoising dont use wall pixel to fill"
            fill_donor_mask = ~np.isin(cleaned_mask, [2, 3, 4, INVALID_FLAG])
            if np.any(fill_donor_mask):
                _, indices = distance_transform_edt(~fill_donor_mask, return_indices=True)
                cleaned_mask[invalid_mask] = cleaned_mask[tuple(indices[:, invalid_mask])]
        return cleaned_mask

    def orthogonalize_polygon(self, pts):
        """Snaps a polygon to orthogonal segments (H/V)."""
        n = len(pts)
        if n < 3: return pts
        ortho_pts = []
        for i in range(n):
            p1 = pts[i]
            p2 = pts[(i + 1) % n]
            ortho_pts.append(p1)
            if abs(p2[0] - p1[0]) > abs(p2[1] - p1[1]):
                ortho_pts.append([p2[0], p1[1]])
            else:
                ortho_pts.append([p1[0], p2[1]])
        return np.array(ortho_pts)

    def project_rectangle_from_two_edges(self, pts, area_threshold=5000):
        """
        If a small room has two adjacent orthogonal edges, 
        project them to form a perfect rectangle.
        """
        n = len(pts)
        if n < 3: return None
        
        # Calculate approximate area to see if it's "small"
        poly_area = cv2.contourArea(pts.astype(np.int32))
        if poly_area > area_threshold: return None

        # Find best two adjacent edges that are long and nearly orthogonal
        best_rect = None
        max_score = 0
        
        for i in range(n):
            p1 = pts[i]
            p2 = pts[(i + 1) % n]
            p3 = pts[(i + 2) % n]
            
            v1 = p2 - p1
            v2 = p3 - p2
            
            len1 = np.linalg.norm(v1)
            len2 = np.linalg.norm(v2)
            
            if len1 < 10 or len2 < 10: continue
            
            # Check orthogonality (dot product close to 0)
            dot = abs(np.dot(v1, v2) / (len1 * len2))
            if dot < 0.2: # Nearly orthogonal
                # Project p3 to form rectangle with p1, p2
                # Resulting 4th point p4 = p1 + v2 (vector addition)
                p4 = p1 + v2
                rect_pts = np.array([p1, p2, p3, p4], dtype=np.int32)
                score = len1 + len2
                if score > max_score:
                    max_score = score
                    best_rect = rect_pts
                    
        return best_rect

    def approximate_orthogonal_polygons(self, semantic_mask, target_classes=[5, 6]):
        """
        Fits rectangles (k=4) or L-shapes (k=6) to functional rooms.
        Uses two-edge projection for small rooms.
        Fills vacated space with Wall (2).
        """
        rect_mask = semantic_mask.copy()
        
        for cls in target_classes:
            mask = (semantic_mask == cls).astype(np.uint8)
            if not np.any(mask): continue
            
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                orig_inst_mask = np.zeros_like(semantic_mask, dtype=np.uint8)
                cv2.drawContours(orig_inst_mask, [contour], 0, 255, -1)
                
                peri = cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
                pts = approx.reshape(-1, 2)
                
                # 1. Try "Two-Edge Projection" for small rooms
                rect_proposal_pts = self.project_rectangle_from_two_edges(pts)
                
                if rect_proposal_pts is not None:
                    ortho_pts = rect_proposal_pts
                else:
                    # 2. Fallback to robust orthogonalization (L-shape etc)
                    ortho_pts = self.orthogonalize_polygon(pts)
                
                ortho_pts = ortho_pts.reshape((-1, 1, 2)).astype(np.int32)
                
                inst_proposal = np.zeros_like(semantic_mask, dtype=np.uint8)
                cv2.drawContours(inst_proposal, [ortho_pts], 0, 255, -1)
                
                # Sovereignty: Don't overwrite other functional areas
                forbidden_mask = np.isin(semantic_mask, [5, 6]) & (orig_inst_mask == 0)
                
                vacated_mask = (orig_inst_mask == 255) & (inst_proposal == 0)
                allowed_expansion = (inst_proposal == 255) & (~forbidden_mask)
                
                # User rules: 
                # 1. Expand with host class
                # 2. Vacated space: 
                #    - If it was "connected" to Blue (1), fill with Blue (1) to avoid new walls.
                #    - Otherwise fill with Wall (2).
                if np.any(vacated_mask):
                    blue_mask = (semantic_mask == 1).astype(np.uint8)
                    # Dilate blue slightly to find pixels adjacent to blue rooms
                    blue_connected = cv2.dilate(blue_mask, np.ones((5,5), np.uint8), iterations=1)
                    
                    fill_with_blue = vacated_mask & (blue_connected > 0)
                    fill_with_wall = vacated_mask & (blue_connected == 0)
                    
                    rect_mask[fill_with_blue] = 1
                    rect_mask[fill_with_wall] = 2

                rect_mask[allowed_expansion] = cls
                
        return rect_mask

    def majority_vote_in_enclosed_rooms(self, semantic_mask, max_area_threshold=8000):
        refined = semantic_mask.copy()
        boundary_classes = [0, 2, 3, 4]
        boundary_mask = np.isin(semantic_mask, boundary_classes).astype(np.uint8)
        enclosed_spaces = (1 - boundary_mask).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(enclosed_spaces, connectivity=4)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] <= max_area_threshold:
                room_mask = (labels == i)
                pixels_in_room = semantic_mask[room_mask]
                counts = np.bincount(pixels_in_room, minlength=7)
                for cls in boundary_classes: counts[cls] = 0
                majority_class = np.argmax(counts)
                if counts[majority_class] > 0:
                    refined[room_mask] = majority_class
        return refined

    def fill_interior_background(self, semantic_mask):
        h, w = semantic_mask.shape
        bg_mask = (semantic_mask == 0).astype(np.uint8)
        exterior_bg = bg_mask.copy()
        flood_mask = np.zeros((h + 2, w + 2), np.uint8)
        for x, y in [(0, 0), (0, h-1), (w-1, 0), (w-1, h-1)]:
            if exterior_bg[y, x] == 1:
                cv2.floodFill(exterior_bg, flood_mask, (x, y), 2)
        refined = semantic_mask.copy()
        refined[exterior_bg == 1] = 1
        return refined

    def extract_individual_rooms_watershed(self, semantic_mask):
        instance_mask = np.zeros_like(semantic_mask, dtype=np.int32)
        current_id = 1
        for cls in [5, 6]:
            cls_mask = (semantic_mask == cls).astype(np.uint8)
            num_labels, labels = cv2.connectedComponents(cls_mask, connectivity=4)
            for i in range(1, num_labels):
                instance_mask[labels == i] = current_id
                current_id += 1
        blue_mask = (semantic_mask == 1).astype(np.uint8)
        if np.any(blue_mask):
            obstacle_mask = np.isin(semantic_mask, [2, 4]).astype(np.uint8)
            door_mask = (semantic_mask == 3).astype(np.uint8)
            core_blue = (blue_mask & ~(obstacle_mask | door_mask)).astype(np.uint8)
            if np.any(core_blue):
                num_regions, regions = cv2.connectedComponents(core_blue, connectivity=4)
                final_markers = np.zeros_like(core_blue, dtype=np.int32)
                marker_offset = 1 
                for r in range(1, num_regions):
                    region_mask = (regions == r).astype(np.uint8)
                    dist = cv2.distanceTransform(region_mask, cv2.DIST_L2, 5)
                    max_d = np.max(dist)
                    _, peaks = cv2.threshold(dist, 0.5 * max_d if max_d > 0 else 0, 255, 0)
                    num_sub, sub_markers = cv2.connectedComponents(np.uint8(peaks))
                    if num_sub <= 1:
                        y, x = np.unravel_index(np.argmax(dist), dist.shape)
                        final_markers[y, x] = marker_offset + 1
                        marker_offset += 1
                    else:
                        for s in range(1, num_sub):
                            final_markers[sub_markers == s] = marker_offset + 1
                            marker_offset += 1
                final_markers += 1
                final_markers[(core_blue == 1) & (final_markers == 1)] = 0
                rgb_room = cv2.cvtColor(core_blue * 255, cv2.COLOR_GRAY2BGR)
                markers = cv2.watershed(rgb_room, final_markers)
                for i in range(2, marker_offset + 1):
                    instance_mask[(markers == i) & (blue_mask == 1)] = current_id
                    current_id += 1
        functional_mask = np.isin(semantic_mask, [1, 5, 6])
        unassigned = functional_mask & (instance_mask == 0)
        if np.any(unassigned):
            num_un, labels_un = cv2.connectedComponents(unassigned.astype(np.uint8), connectivity=4)
            for i in range(1, num_un):
                instance_mask[labels_un == i] = current_id
                current_id += 1
        return instance_mask

    def merge_small_instances(self, instance_mask, min_area=1000):
        refined_instances = instance_mask.copy()
        ids = np.unique(instance_mask); ids = ids[ids > 0]
        areas = {id: np.sum(instance_mask == id) for id in ids}
        for inst_id in sorted(ids, key=lambda x: areas[x]):
            if areas[inst_id] < min_area:
                mask = (refined_instances == inst_id).astype(np.uint8)
                dilated = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=2)
                neighbor_ids = np.unique(refined_instances[dilated > 0])
                neighbor_ids = neighbor_ids[(neighbor_ids != inst_id) & (neighbor_ids > 0)]
                if len(neighbor_ids) > 0:
                    best_neighbor = max(neighbor_ids, key=lambda x: areas.get(x, 0))
                    refined_instances[refined_instances == inst_id] = best_neighbor
                    areas[best_neighbor] += areas[inst_id]
        return refined_instances

    def colorize_semantic(self, semantic_mask):
        h, w = semantic_mask.shape
        color_img = np.zeros((h, w, 3), dtype=np.uint8)
        for cls in range(len(self.colors)):
            color_img[semantic_mask == cls] = self.colors[cls]
        return color_img

    def colorize_instances(self, instance_mask, semantic_mask=None):
        num_instances = np.max(instance_mask)
        if num_instances == 0: return np.zeros((*instance_mask.shape, 3), dtype=np.uint8)
        np.random.seed(42); colors = np.random.randint(50, 255, size=(num_instances + 1, 3), dtype=np.uint8)
        colors[0] = [0, 0, 0]; viz = colors[instance_mask]
        if semantic_mask is not None:
            for cls in [2, 3, 4]: viz[semantic_mask == cls] = self.colors[cls]
        return viz

def run_post_processing(semantic_mask_dense):
    pp = FloorPlanPostProcessor(semantic_mask_dense.shape)
    
    # 1. Denoising
    denoised = pp.remove_semantic_islands(semantic_mask_dense, min_area=1200)
    denoised = pp.majority_vote_in_enclosed_rooms(denoised, max_area_threshold=8000)
    denoised = pp.fill_interior_background(denoised)
    viz_denoised = pp.colorize_semantic(denoised)
    
    # 2. Orthogonal Rectangularization (Supports L-shapes + Projection)
    rect = pp.approximate_orthogonal_polygons(denoised, target_classes=[5, 6])
    viz_rect = pp.colorize_semantic(rect)
    
    # 3. Instance Extraction
    room_instances = pp.extract_individual_rooms_watershed(rect)
    room_instances = pp.merge_small_instances(room_instances, min_area=1000)
    
    num_rooms = len(np.unique(room_instances)) - 1
    
    return {
        'denoised_semantic': denoised,
        'rect_semantic': rect,
        'room_instances': room_instances,
        'num_rooms': num_rooms,
        'viz_denoised': viz_denoised,
        'viz_rect': viz_rect,
        'viz_semantic': pp.colorize_semantic(rect),
        'viz_instances': pp.colorize_instances(room_instances, semantic_mask=rect)
    }
