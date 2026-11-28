import argparse
import csv
import json
import os
import shutil
import subprocess
from pathlib import Path

import networkx as nx
import numpy as np
import pydicom

try:
    import nibabel as nib
except ImportError:
    nib = None


MASK_NAMES = ("trachea_airways.nii.gz", "lung_airways.nii.gz")
AIRWAY_STAGES = ["2", "3", "4", "5", "6", "7"]


def _series_files(folder):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    files = sorted(f for f in folder.rglob("*") if f.is_file())
    if not files:
        raise FileNotFoundError(f"No files in {folder} (including subfolders)")
    return files


def _read_header(path):
    return pydicom.dcmread(path, force=True, stop_before_pixels=True)


def _orientation(ds):
    iop = ds.get("ImageOrientationPatient")
    if iop is None:
        return "unknown"
    row = np.array([float(v) for v in iop[:3]])
    column = np.array([float(v) for v in iop[3:]])
    normal = np.cross(row, column)
    axis = int(np.argmax(np.abs(normal)))
    return ["sagittal", "coronal", "axial"][axis]


def _number(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def organize_dicom(source_folder, target_folder):
    source_folder = Path(source_folder)
    target_folder = Path(target_folder)
    dicom_files = [f for f in source_folder.iterdir() if f.is_file()]
    total = len(dicom_files)
    print(f"Found {total} files")

    copied, errors = 0, 0
    for i, f in enumerate(dicom_files, start=1):
        try:
            ds = _read_header(f)
            patient = ds.get("PatientID", "unknown") or "unknown"
            description = str(ds.get("SeriesDescription", "unknown_series") or "unknown_series")
            description = description.replace(" ", "_").replace(",", "")
            series_uid = str(ds.get("SeriesInstanceUID", "unknown_uid"))
            destination = target_folder / str(patient) / description / series_uid
            destination.mkdir(parents=True, exist_ok=True)
            name = f.name if f.suffix else f.name + ".dcm"
            shutil.copy2(f, destination / name)
            copied += 1
        except Exception as e:
            print(f"Error with {f.name}: {e}")
            errors += 1
        if i % 500 == 0 or i == total:
            print(f"Processed {i}/{total} files...")

    print(f"Done. Copied: {copied}, errors: {errors}, total: {total}")
    if copied + errors != total:
        print("WARNING: the counts do not match, check before continuing.")
    return {"total": total, "copied": copied, "errors": errors}


def series_spacing(series_folder):
    px, py, thicknesses = [], [], []
    files = _series_files(series_folder)
    for f in files:
        try:
            ds = _read_header(f)
        except Exception:
            continue
        spacing = ds.get("PixelSpacing")
        thickness = _number(ds.get("SliceThickness"))
        if spacing is not None:
            px.append(float(spacing[0]))
            py.append(float(spacing[1]))
        if thickness is not None:
            thicknesses.append(thickness)
    if not px or not thicknesses:
        raise ValueError(f"PixelSpacing or SliceThickness missing in {series_folder}")

    constant = all(max(v) - min(v) < 1e-6 for v in (px, py, thicknesses))
    mean = (np.mean(px) + np.mean(py) + np.mean(thicknesses)) / 3
    return {
        "n_files": len(files),
        "pixel_x_min": min(px), "pixel_x_max": max(px),
        "pixel_y_min": min(py), "pixel_y_max": max(py),
        "thickness_min": min(thicknesses), "thickness_max": max(thicknesses),
        "constant": constant,
        "mean_spacing_mm": float(mean),
    }


def series_index(root_folder, output_name="series_index.csv"):
    root_folder = Path(root_folder)
    series_folders = sorted({f.parent for f in root_folder.rglob("*") if f.is_file()})
    rows = []
    for folder in series_folders:
        files = [f for f in folder.iterdir() if f.is_file()]
        try:
            ds = _read_header(files[0])
            sp = series_spacing(folder)
        except Exception as e:
            print(f"Skipped {folder.name}: {e}")
            continue

        z = []
        for f in files:
            try:
                position = _read_header(f).get("ImagePositionPatient")
                if position is not None:
                    z.append(float(position[2]))
            except Exception:
                pass
        coverage = (max(z) - min(z)) if z else None

        rows.append({
            "folder": folder.name,
            "n_files": len(files),
            "manufacturer": ds.get("Manufacturer"),
            "scanner_model": ds.get("ManufacturerModelName"),
            "series_description": ds.get("SeriesDescription"),
            "image_type": "/".join(str(v) for v in ds.get("ImageType", [])),
            "orientation": _orientation(ds),
            "kernel": str(ds.get("ConvolutionKernel", "")),
            "kvp": ds.get("KVP"),
            "pixel_mm": round(sp["pixel_x_min"], 4),
            "thickness_mm": round(sp["thickness_min"], 3),
            "constant_spacing": sp["constant"],
            "mean_spacing_mm": round(sp["mean_spacing_mm"], 4),
            "z_coverage_mm": round(coverage, 1) if coverage is not None else None,
        })

    if not rows:
        print("No series found.")
        return []
    with open(output_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Index saved to {output_name}: {len(rows)} series")
    return rows


def describe_series(folder, label=""):
    files = _series_files(folder)
    ds = _read_header(files[0])
    print(f"--- {label or Path(folder).name} ---")
    print(f"  Files:               {len(files)}")
    print(f"  Scanner model:       {ds.get('ManufacturerModelName')}")
    print(f"  Series description:  {ds.get('SeriesDescription')}")
    print(f"  Orientation:         {_orientation(ds)}")
    print(f"  Pixel spacing:       {ds.get('PixelSpacing')}")
    print(f"  Slice thickness:     {ds.get('SliceThickness')}")
    print(f"  Kernel:              {ds.get('ConvolutionKernel')}")
    print(f"  KVP:                 {ds.get('KVP')}")
    print()
    return ds


def find_mask(folder):
    folder = Path(folder)
    for name in MASK_NAMES:
        path = folder / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No airway mask ({', '.join(MASK_NAMES)}) in {folder}")


def check_mask(mask_path):
    if nib is None:
        raise ImportError("nibabel is required: pip install nibabel")
    image = nib.load(mask_path)
    data = image.get_fdata()
    voxel = tuple(round(float(z), 4) for z in image.header.get_zooms()[:3])
    print(f"Volume shape: {data.shape}")
    print(f"Mask voxel size (mm): {voxel}")

    ratio = max(voxel) / min(voxel) if min(voxel) > 0 else float("inf")
    print(f"Anisotropy (longest side / shortest side): {ratio:.2f}")
    if ratio > 1.2:
        print("  WARNING: the voxels are not cubic. Airway assumes cubic 0.5 mm voxels and does not\n"
              "  resample. Use convert_to_npz(..., target_spacing=0.5).")

    print(f"Non-zero voxels: {int(np.count_nonzero(data))}")
    if np.count_nonzero(data) == 0:
        print("WARNING: empty mask, the segmentation did not find the airways.")
    return data


def _crop_to_content(data, margin=10):
    positions = np.nonzero(data)
    if len(positions[0]) == 0:
        return data, (0, 0, 0)
    slices = []
    starts = []
    for axis, indices in enumerate(positions):
        first = max(int(indices.min()) - margin, 0)
        last = min(int(indices.max()) + margin + 1, data.shape[axis])
        slices.append(slice(first, last))
        starts.append(first)
    return data[tuple(slices)], tuple(starts)


def _resample_nearest(data, zoom):
    for axis, factor in enumerate(zoom):
        if abs(factor - 1.0) < 1e-6:
            continue
        old = data.shape[axis]
        new = max(int(round(old * factor)), 1)
        indices = np.minimum(((np.arange(new) + 0.5) / factor).astype(np.int64), old - 1)
        data = np.take(data, indices, axis=axis)
    return data


def convert_to_npz(mask_path, patient_output_folder,
                   target_spacing=0.5, axis_order="airway", crop=True,
                   head_first=True):
    if nib is None:
        raise ImportError("nibabel is required: pip install nibabel")
    if axis_order not in ("airway", "original"):
        raise ValueError("axis_order must be 'airway' or 'original'")

    patient_output_folder = Path(patient_output_folder)
    patient_output_folder.mkdir(parents=True, exist_ok=True)

    image = nib.load(mask_path)
    if axis_order == "airway":
        image = nib.as_closest_canonical(image)
    voxel = [float(z) for z in image.header.get_zooms()[:3]]
    model = (np.asarray(image.dataobj) > 0).astype(np.int8)
    print(f"Mask read: shape {model.shape}, voxel {tuple(round(v, 4) for v in voxel)} mm")

    if crop:
        before = model.shape
        model, _ = _crop_to_content(model)
        print(f"Cropped to content: {before} -> {model.shape}")

    if target_spacing:
        zoom = [v / float(target_spacing) for v in voxel]
        model = _resample_nearest(model, zoom)
        voxel = [float(target_spacing)] * 3
        print(f"Resampled to cubic voxels of {target_spacing} mm: shape {model.shape}")

    if axis_order == "airway":
        model = np.ascontiguousarray(np.transpose(model, (2, 0, 1)))
        voxel = [voxel[2], voxel[0], voxel[1]]
        print(f"Axes reordered for Airway (transverse, sagittal, frontal): {model.shape}")

        if head_first:
            model = np.ascontiguousarray(model[::-1])
            print("  first axis flipped: slice 0 is now the closest to the head")

        per_slice = model.reshape(model.shape[0], -1).sum(axis=1)
        present = np.nonzero(per_slice)[0]
        if len(present):
            k = max(1, int(round(10.0 / voxel[0])))
            head_side = present[:k] if head_first else present[-k:]
            n_voxels = float(np.median(per_slice[head_side]))
            area = n_voxels * voxel[1] * voxel[2]
            diameter = 2.0 * (area / np.pi) ** 0.5
            print(f"  slices with mask: from {present[0]} to {present[-1]}")
            print(f"  first 10 mm on the head side: median section {area:.0f} mm2, "
                  f"equivalent diameter {diameter:.1f} mm")
            if 8.0 <= diameter <= 25.0:
                print("  plausible for a tracheal section: orientation likely correct.")
            else:
                print("  WARNING: an adult trachea is about 13-20 mm in diameter.\n"
                      "  A very different value means the trachea is not on that side:\n"
                      f"  try again with head_first={not head_first}.")

    path = patient_output_folder / "model.npz"
    np.savez_compressed(path, model)
    print(f"Non-zero voxels: {int(np.count_nonzero(model))}")
    print(f"model.npz created in: {patient_output_folder}")
    return path


def tree_summary(graphml_path, label=""):
    g = nx.read_graphml(graphml_path)
    length = sum(float(d.get("weight", 0)) for _, _, d in g.edges(data=True))
    print(f"--- {label or Path(graphml_path).parent.name} ---")
    print(f"  Nodes: {g.number_of_nodes()}, Branches: {g.number_of_edges()}")
    print(f"  Total length (voxels): {length:.1f}")
    if g.number_of_nodes() <= 1:
        print("  WARNING: empty tree.")
    return g


def _branch_level(g, node_from, node_to):
    for node in (node_to, node_from):
        value = g.nodes[node].get("level", g.nodes[node].get("generation"))
        if value is not None:
            try:
                return int(float(value))
            except (TypeError, ValueError):
                pass
    return None


def tree_profile(graphml_path, spacing_mm):
    g = nx.read_graphml(graphml_path)
    per_level = {}
    total_length = 0.0
    without_level = 0

    for node_from, node_to, data in g.edges(data=True):
        length = float(data.get("weight", 0.0)) * float(spacing_mm)
        total_length += length
        level = _branch_level(g, node_from, node_to)
        if level is None:
            without_level += 1
            continue
        entry = per_level.setdefault(level, {"branches": 0, "length_mm": 0.0})
        entry["branches"] += 1
        entry["length_mm"] += length

    levels = sorted(per_level)
    return {
        "nodes": g.number_of_nodes(),
        "branches": g.number_of_edges(),
        "total_length_mm": total_length,
        "max_generation": max(levels) if levels else None,
        "branches_without_level": without_level,
        "per_level": per_level,
        "spacing_mm": float(spacing_mm),
    }


def compare_trees(trees, output_name=None):
    profiles = []
    for tree in trees:
        profile = tree_profile(tree["tree_path"], tree["spacing_mm"])
        profile["label"] = tree["label"]
        profiles.append(profile)

    spacings = {p["spacing_mm"] for p in profiles}
    if len(spacings) > 1:
        print("WARNING: the trees have different spacings " + str(sorted(spacings)) +
              ";\n  the lengths are not directly comparable.\n")

    print("SUMMARY")
    print(f"{'':24}" + "".join(f"{p['label']:>16}" for p in profiles))
    summary_rows = [
        ("nodes", lambda p: f"{p['nodes']}"),
        ("branches", lambda p: f"{p['branches']}"),
        ("max generation", lambda p: f"{p['max_generation']}"),
        ("total length (mm)", lambda p: f"{p['total_length_mm']:.1f}"),
        ("mm per voxel", lambda p: f"{p['spacing_mm']:.3f}"),
    ]
    for name, extract in summary_rows:
        print(f"{name:24}" + "".join(f"{extract(p):>16}" for p in profiles))

    missing = sum(p["branches_without_level"] for p in profiles)
    if missing:
        print(f"\n{missing} branches without a generation attribute: excluded from the table by level.")

    levels = sorted({l for p in profiles for l in p["per_level"]})
    print("\nBRANCHES PER GENERATION")
    print(f"{'gen':>4}" + "".join(f"{p['label']:>16}" for p in profiles))
    for level in levels:
        cells = []
        for p in profiles:
            entry = p["per_level"].get(level)
            cells.append(f"{entry['branches']:>7} {entry['length_mm']:>7.0f}" if entry else f"{'-':>15}")
        print(f"{level:>4}" + "".join(f"{c:>16}" for c in cells))
    print("  (for each generation: number of branches and total length in mm)")

    if output_name:
        with open(output_name, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["tree", "generation", "branches", "length_mm", "spacing_mm"])
            for p in profiles:
                for level in sorted(p["per_level"]):
                    entry = p["per_level"][level]
                    writer.writerow([p["label"], level, entry["branches"],
                                     round(entry["length_mm"], 2), p["spacing_mm"]])
        print(f"\nTable saved to: {output_name}")

    return profiles


def _run(command, print_only, environment=None):
    print("\n$ " + " ".join(f'"{c}"' if " " in str(c) else str(c) for c in command), flush=True)
    if print_only:
        return
    if shutil.which(command[0]) is None:
        raise FileNotFoundError(
            f"Program '{command[0]}' not found. Is the Python environment where it is "
            f"installed active?")
    result = subprocess.run([str(c) for c in command], env=environment)
    if result.returncode != 0:
        raise RuntimeError(f"'{command[0]}' ended with an error (code "
                           f"{result.returncode}). See the lines above for the reason.")


def run_patient(code, data_folder, series_folder=None, mask=None,
                segmentation_folder=None, target_spacing=0.5, print_only=False):
    if (series_folder is None) == (mask is None):
        raise ValueError("Give either the DICOM series folder or a ready mask, not both.")
    data = Path(data_folder)
    print(f"=== Case {code} ===")

    if mask is None:
        output = (Path(segmentation_folder) if segmentation_folder
                  else data.parent / "segmentations" / code)
        if not print_only:
            output.mkdir(parents=True, exist_ok=True)
        print("\n[1/5] TotalSegmentator: about 35-40 minutes without GPU, a few minutes with GPU.")
        _run(["TotalSegmentator", "-i", series_folder, "-o", output,
              "-ta", "lung_vessels", "--nr_thr_saving", "1"], print_only)
        mask = output / MASK_NAMES[0] if print_only else find_mask(output)
    else:
        print("\n[1/5] Segmentation skipped: using the given mask.")
    mask = Path(mask)

    npz_folder = data / "stage-01" / code
    if print_only:
        print(f"\n[2/5] check of {mask}")
        print(f"[3/5] conversion to {npz_folder / 'model.npz'} "
              f"(cubic voxels of {target_spacing} mm)")
    else:
        if not mask.exists():
            raise FileNotFoundError(f"Mask not found: {mask}")
        print("\n[2/5] Mask check")
        mask_data = check_mask(mask)
        if np.count_nonzero(mask_data) == 0:
            raise RuntimeError("The mask is empty: Airway cannot be run.")
        print("\n[3/5] Conversion for Airway")
        convert_to_npz(mask, npz_folder, target_spacing=target_spacing)

    print("\n[4/5] Airway, stages 2-7: usually a few minutes.")
    if not print_only:
        for stage in AIRWAY_STAGES:
            shutil.rmtree(data / f"stage-{int(stage):02d}" / code, ignore_errors=True)
    environment = dict(os.environ, MPLBACKEND="Agg")
    _run(["airway", "stages", *AIRWAY_STAGES, "--path", data, "--patients", code, "-f", "-v"],
         print_only, environment)

    tree = data / "stage-07" / code / "tree.graphml"
    airway_mask = data / "stage-02" / code / "reduced_model.npz"
    print("\n[5/5] Summary")
    if not print_only:
        if not tree.exists() or not airway_mask.exists():
            raise FileNotFoundError(f"Airway did not produce {tree}: a stage stopped. "
                                    "Look for 'STDERR' and 'Traceback' in the output above.")
        tree_summary(tree, code)
        profile = tree_profile(tree, target_spacing)
        print(f"  Maximum generation: {profile['max_generation']}")
        print(f"  Total length: {profile['total_length_mm']:.0f} mm")
    print(f"\nTree:   {tree}")
    print(f"Mask used by Airway (for the radius measurement): {airway_mask}")
    print(f"Spacing to use in the analysis: {target_spacing} mm")
    print("\nNext step: python measure_trees.py <data_folder>")
    return {"mask": mask, "model_npz": npz_folder / "model.npz",
            "tree": tree, "airway_mask": airway_mask,
            "spacing_mm": target_spacing}


def _load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bronchial tree extraction pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("patient", help="process one case from start to end")
    p.add_argument("code", help="anonymous case code")
    p.add_argument("--data", required=True, help="Airway working folder (contains stage-01)")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--series", help="DICOM folder of the axial series")
    source.add_argument("--mask", help="existing airway mask (skips TotalSegmentator)")
    p.add_argument("--segmentation", help="output folder of TotalSegmentator")
    p.add_argument("-s", "--target-spacing", type=float, default=0.5)
    p.add_argument("--print-only", action="store_true", help="show the commands without running them")

    p = sub.add_parser("organize", help="split raw DICOM files into one folder per series")
    p.add_argument("source")
    p.add_argument("target")

    p = sub.add_parser("index", help="CSV with one row per DICOM series")
    p.add_argument("folder")
    p.add_argument("-o", "--output", default="series_index.csv")

    p = sub.add_parser("spacing", help="spacing of a series, checked on all files")
    p.add_argument("folder")

    p = sub.add_parser("mask", help="check an airway mask")
    p.add_argument("path")

    p = sub.add_parser("npz", help="convert the mask to model.npz")
    p.add_argument("mask")
    p.add_argument("output")
    p.add_argument("-s", "--target-spacing", type=float, default=0.5,
                   help="side of the cubic voxel in mm (0 keeps the original grid)")
    p.add_argument("--axis-order", choices=("airway", "original"), default="airway")
    p.add_argument("--no-crop", action="store_true")
    p.add_argument("--feet-first", action="store_true")

    p = sub.add_parser("tree", help="nodes, branches and total length of a tree.graphml")
    p.add_argument("path")

    p = sub.add_parser("compare", help="compare trees generation by generation")
    p.add_argument("config")
    p.add_argument("-o", "--output", default="tree_comparison.csv")

    args = parser.parse_args(argv)
    if args.command == "patient":
        run_patient(args.code, args.data, series_folder=args.series, mask=args.mask,
                    segmentation_folder=args.segmentation,
                    target_spacing=args.target_spacing, print_only=args.print_only)
    elif args.command == "organize":
        print(json.dumps(organize_dicom(args.source, args.target), indent=2))
    elif args.command == "index":
        series_index(args.folder, args.output)
    elif args.command == "spacing":
        print(json.dumps(series_spacing(args.folder), indent=2))
    elif args.command == "mask":
        check_mask(args.path)
    elif args.command == "npz":
        convert_to_npz(args.mask, args.output,
                       target_spacing=args.target_spacing or None,
                       axis_order=args.axis_order,
                       crop=not args.no_crop,
                       head_first=not args.feet_first)
    elif args.command == "tree":
        tree_summary(args.path)
    elif args.command == "compare":
        compare_trees(_load_config(args.config), args.output)


if __name__ == "__main__":
    main()
