import cv2
import json
import numpy as np
import pandas as pd
import os

DATA_DIR = "data"

# -----------------------------
# Helper: resolve real image path
# -----------------------------
def resolve_real_image_path(cad_id):
    short_id = cad_id.lstrip("0").zfill(3)
    p1 = os.path.join(DATA_DIR, f"{cad_id}_real.jpeg")
    p2 = os.path.join(DATA_DIR, f"{short_id}_real.jpeg")
    if os.path.exists(p1):
        return p1
    if os.path.exists(p2):
        return p2
    return None


# -----------------------------
# Helper: classify part type
# -----------------------------
def get_part_type(part_name):
    name = part_name.lower()
    if "bolt" in name or "nut" in name or "washer" in name:
        return "FASTENER"
    return "STRUCTURAL"


# -----------------------------
# Main per-CAD processing
# -----------------------------
def check_parts_for_id(cad_id):
    print(f"\n📦 CAD ID: {cad_id}")

    mask_path = os.path.join(DATA_DIR, f"{cad_id}_Mask.bmp")
    json_path = os.path.join(DATA_DIR, f"{cad_id}_PartNamesToPixelMap.json")
    real_path = resolve_real_image_path(cad_id)

    if not os.path.exists(mask_path) or real_path is None:
        print("⚠️ Missing files")
        return

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    real = cv2.imread(real_path)

    if mask is None or real is None:
        print("⚠️ File read error")
        return

    # 🔑 Resize mask to real image size (label-safe)
    mask = cv2.resize(
        mask,
        (real.shape[1], real.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    with open(json_path) as f:
        data = json.load(f)

    results = []

    # -----------------------------
    # Iterate over all JSON-defined parts
    # -----------------------------
    for _, parts in data.items():
        for part in parts:
            name = part["Name"]
            stencil = part["StencilValue"]
            part_type = get_part_type(name)

            part_mask = (mask == stencil).astype(np.uint8)
            area = cv2.countNonZero(part_mask)

            # -----------------------------
            # STRUCTURAL PART LOGIC
            # -----------------------------
            if part_type == "STRUCTURAL":
                if area > 1000:
                    status = "PRESENT"
                else:
                    status = "ABSENT"

            # -----------------------------
            # FASTENER LOGIC
            # -----------------------------
            else:
                if area == 0:
                    status = "ABSENT"
                else:
                    pixels = gray[part_mask == 1]
                    edge_pixels = edges[part_mask == 1]

                    intensity_std = np.std(pixels) if pixels.size > 0 else 0
                    edge_density = np.count_nonzero(edge_pixels) / pixels.size if pixels.size > 0 else 0

                    # Fasteners → metallic texture + edges
                    if intensity_std > 8 or edge_density > 0.05:
                        status = "PRESENT"
                    else:
                        status = "ABSENT"

            results.append((name, part_type, status))

    # -----------------------------
    # Output table
    # -----------------------------
    df = pd.DataFrame(results, columns=["Part Name", "Part Type", "Status"])
    print(df)

    return df


# =============================
# RUN FOR ALL CAD IDS
# =============================
if __name__ == "__main__":

    cad_ids = sorted(
        f.replace("_CAD.png", "")
        for f in os.listdir(DATA_DIR)
        if f.endswith("_CAD.png")
    )

    print("Found CAD IDs:", cad_ids)

    for cad_id in cad_ids:
        check_parts_for_id(cad_id)
