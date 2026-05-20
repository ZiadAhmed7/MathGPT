import random
import shutil
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import xml.etree.ElementTree as ET

import idx2numpy

IMG_SIZE = 28
SAMPLES  = 3000
SEED     = 42

random.seed(SEED)
np.random.seed(SEED)

# ─── PATHS ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Cleaned EMNIST raw binary files path
RAW = DATA_DIR / "dataset" / "raw" / "EMNIST"

# CROHME inkml folders (train / test / valid live here)
CROHME_ROOT = DATA_DIR / "dataset" / "raw" / "crohme2019"

PROCESSED = DATA_DIR / "dataset" / "processed"
TRAIN     = PROCESSED / "train"
VAL       = PROCESSED / "val"
TEST      = PROCESSED / "test"

# ─── CLASS DEFINITIONS (Aligned with standard 23 classes) ─────────────────────
DIGITS = {str(i): str(i) for i in range(10)}

# Folder-name  →  CROHME label(s) that map to it
OPERATORS = {
    "plus":     ["+"],
    "minus":    ["-"],
    "multiply": ["\\times"],
    "divide":   ["\\div", "/"],
    "equals":   ["="],
    "lparen":   ["("],
    "rparen":   [")"],
}

LETTERS = {
    "letter_x": "x",
    "letter_y": "y",
    "letter_z": "z",
    "letter_a": "a",
    "letter_b": "b",
    "letter_n": "n",
}

# Flat operator dictionary used for mapping
OPERATORS_FLAT = {k: v[0] for k, v in OPERATORS.items()}

CLASSES     = {**DIGITS, **OPERATORS_FLAT, **LETTERS}
CLASS_NAMES = list(CLASSES.keys())

# ─── EMNIST LOADERS ───────────────────────────────────────────────────────────
def load_digits():
    print("\n[1] Loading EMNIST DIGITS...")
    base = RAW
    tr_img = idx2numpy.convert_from_file(str(base / "emnist-digits-train-images-idx3-ubyte"))
    tr_lbl = idx2numpy.convert_from_file(str(base / "emnist-digits-train-labels-idx1-ubyte"))
    te_img = idx2numpy.convert_from_file(str(base / "emnist-digits-test-images-idx3-ubyte"))
    te_lbl = idx2numpy.convert_from_file(str(base / "emnist-digits-test-labels-idx1-ubyte"))
    print(f"   digits train: {len(tr_img)}  test: {len(te_img)}")
    return (tr_img, tr_lbl), (te_img, te_lbl)


def load_letters():
    print("\n[2] Loading EMNIST LETTERS...")
    base = RAW
    tr_img = idx2numpy.convert_from_file(str(base / "emnist-letters-train-images-idx3-ubyte"))
    tr_lbl = idx2numpy.convert_from_file(str(base / "emnist-letters-train-labels-idx1-ubyte"))
    te_img = idx2numpy.convert_from_file(str(base / "emnist-letters-test-images-idx3-ubyte"))
    te_lbl = idx2numpy.convert_from_file(str(base / "emnist-letters-test-labels-idx1-ubyte"))
    print(f"   letters train: {len(tr_img)}  test: {len(te_img)}")
    return (tr_img, tr_lbl), (te_img, te_lbl)


# ─── IMAGE HELPERS ────────────────────────────────────────────────────────────
def center(img: np.ndarray) -> np.ndarray:
    rows = np.any(img > 20, axis=1)
    cols = np.any(img > 20, axis=0)
    if not rows.any() or not cols.any():
        return img
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    crop   = img[rmin:rmax+1, cmin:cmax+1]
    canvas = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    y = (IMG_SIZE - crop.shape[0]) // 2
    x = (IMG_SIZE - crop.shape[1]) // 2
    canvas[y:y+crop.shape[0], x:x+crop.shape[1]] = crop
    return canvas


def fix_emnist(img: np.ndarray) -> np.ndarray:
    img = np.transpose(img)
    img = np.fliplr(img)
    img = np.flip(img, axis=1)
    return img


# ─── EMNIST SAVERS ────────────────────────────────────────────────────────────
def save_digits(images, labels, split):
    print(f"\n[3] Saving DIGITS -> {split}")
    for i in range(len(images)):
        label = str(labels[i])
        img   = fix_emnist(images[i])
        img   = center(img)
        out   = PROCESSED / split / label
        out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(out / f"{label}_{i:06d}.png")


MAP  = {i: chr(ord('a') + i - 1) for i in range(1, 27)}
KEEP = {"x", "y", "z", "a", "b", "n"}

def save_letters(images, labels, split):
    print(f"\n[4] Saving LETTERS -> {split}")
    counters = {k: 0 for k in KEEP}
    for i in range(len(images)):
        l  = labels[i]
        if l not in MAP:
            continue
        ch = MAP[l]
        if ch not in KEEP or counters[ch] >= SAMPLES:
            continue
        img = fix_emnist(images[i])
        img = center(img)
        out = PROCESSED / split / f"letter_{ch}"
        out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(out / f"{ch}_{i:06d}.png")
        counters[ch] += 1


# ─── CROHME OPERATOR EXTRACTION ───────────────────────────────────────────────

# Maps every CROHME annotation string → our folder name
CROHME_LABEL_MAP: dict[str, str] = {}
for folder_name, crohme_labels in OPERATORS.items():
    for lbl in crohme_labels:
        CROHME_LABEL_MAP[lbl] = folder_name


def _parse_inkml(inkml_path: Path) -> dict[str, list[list[tuple[float, float]]]]:
    """
    Parse one .inkml file.
    Returns  { symbol_id: [ [(x,y), ...], [(x,y), ...], ... ] }
    where each inner list is one stroke belonging to that symbol.
    """
    try:
        tree = ET.parse(inkml_path)
    except ET.ParseError:
        return {}

    root = tree.getroot()

    # InkML namespace
    ns_candidates = [
        "{http://www.w3.org/2003/InkML}",
        "",
    ]

    def tag(name, ns):
        return f"{ns}{name}"

    # Auto-detect namespace from first child
    ns = ""
    for child in root:
        if "InkML" in child.tag or "ink" in child.tag.lower():
            ns = "{http://www.w3.org/2003/InkML}"
            break

    # Collect all traces  { traceId: [(x,y),...] }
    traces: dict[str, list[tuple[float, float]]] = {}
    for trace in root.iter(tag("trace", ns)):
        tid  = trace.get("id", "")
        text = (trace.text or "").strip()
        pts  = []
        for token in text.split(","):
            token = token.strip()
            if not token:
                continue
            parts = token.split()
            if len(parts) >= 2:
                try:
                    pts.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    pass
        if tid and pts:
            traces[tid] = pts

    # Collect traceGroups: each group = one symbol
    symbol_strokes: dict[str, list[list[tuple[float, float]]]] = {}

    for tg in root.iter(tag("traceGroup", ns)):
        label = None
        for ann in tg.iter(tag("annotation", ns)):
            if ann.get("type", "").lower() in ("truth", "label", ""):
                label = (ann.text or "").strip()
                break

        if label is None:
            continue

        folder = CROHME_LABEL_MAP.get(label)
        if folder is None:
            continue   # not an operator we want

        strokes = []
        for tv in tg.iter(tag("traceView", ns)):
            ref = tv.get("traceDataRef", "")
            if ref in traces:
                strokes.append(traces[ref])

        if strokes:
            symbol_strokes.setdefault(folder, []).append(strokes)

    return symbol_strokes


def _rasterize(strokes: list[list[tuple[float, float]]]) -> np.ndarray:
    """
    Convert a list of strokes (each a list of (x,y) points) → 28×28 uint8 array.
    """
    all_pts = [pt for stroke in strokes for pt in stroke]
    if not all_pts:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    w = xmax - xmin or 1.0
    h = ymax - ymin or 1.0

    MARGIN = 2
    scale  = (IMG_SIZE - 2 * MARGIN) / max(w, h)

    img  = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
    draw = ImageDraw.Draw(img)

    for stroke in strokes:
        if len(stroke) < 2:
            if stroke:
                px = int((stroke[0][0] - xmin) * scale) + MARGIN
                py = int((stroke[0][1] - ymin) * scale) + MARGIN
                draw.ellipse([px-1, py-1, px+1, py+1], fill=255)
            continue

        scaled = [
            (int((x - xmin) * scale) + MARGIN,
             int((y - ymin) * scale) + MARGIN)
            for x, y in stroke
        ]
        draw.line(scaled, fill=255, width=2)

    return np.array(img)


def _augment_crohme(img_arr: np.ndarray, strength: str = "light") -> np.ndarray:
    """
    Augment a rasterized CROHME image.
    strength="light"  -> mild variation (used on first pass of real samples)
    strength="heavy"  -> stronger variation (used when recycling samples to top up)
    """
    from PIL import ImageFilter, ImageOps

    img = Image.fromarray(img_arr)

    if strength == "light":
        rot_range  = 12
        blur_prob  = 0.35
        blur_max   = 0.6
        noise_max  = 4.0
        scale_prob = 0.0    
    else: 
        rot_range  = 20
        blur_prob  = 0.5
        blur_max   = 1.0
        noise_max  = 7.0
        scale_prob = 0.5    

    img = img.rotate(random.uniform(-rot_range, rot_range), fillcolor=0)

    if random.random() < scale_prob:
        factor = random.uniform(0.75, 1.15)
        new_sz = max(4, int(IMG_SIZE * factor))
        img    = img.resize((new_sz, new_sz), Image.BILINEAR)
        canvas = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
        offset = (IMG_SIZE - new_sz) // 2
        if new_sz <= IMG_SIZE:
            canvas.paste(img, (offset, offset))
        else:
            img = img.crop((-offset, -offset, IMG_SIZE - offset, IMG_SIZE - offset))
            canvas = img
        img = canvas

    if random.random() < blur_prob:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.2, blur_max)))

    if random.random() < 0.3:
        img = ImageOps.mirror(img)

    arr = np.array(img).astype(np.float32)

    arr += np.random.normal(0, random.uniform(1.5, noise_max), arr.shape)
    arr  = np.clip(arr, 0, 255)

    arr[arr < random.randint(18, 38)] = 0

    if strength == "heavy":
        arr *= random.uniform(0.80, 1.20)
        arr  = np.clip(arr, 0, 255)

    return arr.astype(np.uint8)


def generate_ops_crohme():
    """
    1. Walk all CROHME splits -> collect every real operator sample.
    2. Save them all (with light augmentation).
    3. If any class is still below SAMPLES, recycle existing real images
       with heavy augmentation until we reach exactly SAMPLES.
       This guarantees 3000 images per operator with zero synthetic fonts.
    """
    from PIL import ImageFilter

    print("\n[5] Extracting OPERATORS from CROHME dataset...")

    real_strokes: dict[str, list] = {name: [] for name in OPERATORS}

    crohme_splits = ["train", "test", "valid"]
    for cs in crohme_splits:
        folder = CROHME_ROOT / cs
        if not folder.exists():
            print(f"   WARNING: CROHME split not found: {folder}")
            continue
        inkml_files = list(folder.glob("*.inkml"))
        print(f"   [{cs}] {len(inkml_files)} inkml files")
        for inkml_path in inkml_files:
            parsed = _parse_inkml(inkml_path)
            for op_name, occurrences in parsed.items():
                real_strokes[op_name].extend(occurrences)

    counters: dict[str, int] = {name: 0 for name in OPERATORS}
    real_imgs: dict[str, list[np.ndarray]] = {name: [] for name in OPERATORS}

    for op_name, strokes_list in real_strokes.items():
        out_dir = TRAIN / op_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for strokes in strokes_list:
            raw = _rasterize(strokes)
            raw = center(raw)
            real_imgs[op_name].append(raw)

            img = _augment_crohme(raw, strength="light")
            Image.fromarray(img).save(out_dir / f"{op_name}_{counters[op_name]:05d}.png")
            counters[op_name] += 1

    print("\n   -- After real extraction --")
    for name, count in counters.items():
        print(f"   {name:12s}: {count:5d} real samples")

    print("\n   -- Topping up short classes --")
    for op_name in OPERATORS:
        needed = SAMPLES - counters[op_name]
        if needed <= 0:
            continue

        pool = real_imgs[op_name]
        if not pool:
            print(f"   WARNING: {op_name}: 0 real samples - cannot top up, skipping")
            continue

        out_dir = TRAIN / op_name
        print(f"   {op_name}: needs {needed} more images (recycling {len(pool)} real samples)")

        added = 0
        while added < needed:
            base = pool[added % len(pool)]
            img  = _augment_crohme(base, strength="heavy")
            if random.random() < 0.5:
                img = _augment_crohme(img, strength="heavy")
            idx = counters[op_name] + added
            Image.fromarray(img).save(out_dir / f"{op_name}_{idx:05d}.png")
            added += 1

        counters[op_name] += added

    print("\n   -- Final operator counts --")
    for name, count in counters.items():
        status = "[OK]" if count >= SAMPLES else f"WARNING: only {count}"
        print(f"   {name:12s}: {count:5d}  {status}")

    empty = [n for n, c in counters.items() if c == 0]
    if empty:
        print(f"\n   WARNING: NO DATA AT ALL for: {empty}")
        print("   Check CROHME_ROOT path and annotation labels in OPERATORS dict.")


# ─── SPLIT ────────────────────────────────────────────────────────────────────
def split(classes=None):
    print("\n[6] Splitting train -> val / test...")
    target_classes = classes if classes is not None else CLASS_NAMES

    for cls in target_classes:
        src = TRAIN / cls
        if not src.exists():
            continue

        files = list(src.glob("*.png"))
        random.shuffle(files)

        n      = len(files)
        n_test = int(n * 0.10)
        n_val  = int(n * 0.15)

        for f in files[:n_test]:
            d = TEST / cls / f.name
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(d))

        for f in files[n_test:n_test + n_val]:
            d = VAL / cls / f.name
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(d))


# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--operators-only",
        action="store_true",
        help="Skip digits/letters and only (re)build operator images from CROHME"
    )
    args = parser.parse_args()

    print("=" * 60)
    print(" EMNIST DIGITS + LETTERS + CROHME OPERATORS BUILDER")
    print("=" * 60)

    # Clean processed folders if NOT operators-only
    if not args.operators_only:
        if PROCESSED.exists():
            shutil.rmtree(str(PROCESSED))
        PROCESSED.mkdir(parents=True, exist_ok=True)

    # Save EMNIST
    if not args.operators_only:
        (d_tr, d_tr_l), (d_te, d_te_l) = load_digits()
        save_digits(d_tr, d_tr_l, "train")
        save_digits(d_te, d_te_l, "test")

        (l_tr, l_tr_l), (l_te, l_te_l) = load_letters()
        save_letters(l_tr, l_tr_l, "train")
        save_letters(l_te, l_te_l, "test")

    # Save Operators from CROHME inkml
    # Clear existing directories for operators to avoid mixing
    for name in OPERATORS:
        for folder in [TRAIN, VAL, TEST]:
            cls_dir = folder / name
            if cls_dir.exists():
                shutil.rmtree(str(cls_dir))
            cls_dir.mkdir(parents=True, exist_ok=True)

    generate_ops_crohme()

    # Split dataset
    if not args.operators_only:
        split()
    else:
        split(classes=list(OPERATORS.keys()))

    print("\nDONE - Dataset ready")


if __name__ == "__main__":
    main()