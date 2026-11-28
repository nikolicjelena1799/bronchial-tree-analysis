import csv
import sys
from pathlib import Path

import nibabel as nib

root_dir = Path(sys.argv[1]).resolve()
rows = []
for f in sorted(root_dir.rglob("*.nii*")):
    folder = f.relative_to(root_dir).parts[0]
    try:
        img = nib.load(str(f))
        nx_, ny_, nz_ = img.shape[:3]
        px, py, pz = (float(v) for v in img.header.get_zooms()[:3])
        rows.append(dict(folder=folder, file=f.name, pixel_x_mm=round(px, 3), pixel_y_mm=round(py, 3),
                         slice_spacing_mm=round(pz, 3), columns=nx_, rows=ny_, slices=nz_,
                         field_of_view_cm=round(nx_ * px / 10, 1), coverage_cm=round(nz_ * pz / 10, 1)))
    except Exception as error:
        rows.append(dict(folder=folder, file=f.name, pixel_x_mm=f"ERROR: {error}"))
fields = ["folder", "file", "pixel_x_mm", "pixel_y_mm", "slice_spacing_mm", "columns", "rows", "slices",
          "field_of_view_cm", "coverage_cm"]
with open(root_dir / "ct_resolution.csv", "w", newline="", encoding="utf-8") as out:
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
print(f"Read {len(rows)} files. Result in:", root_dir / "ct_resolution.csv")
