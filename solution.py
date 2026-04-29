"""
AutoHDR Challenge — Solution
 
Groups real-estate photos by camera angle using classical computer vision.
 
Pipeline:
    1. Load each image, resize longest side to 1024px.
    2. For each image, extract:
         - a CLAHE-normalized 32x32 grayscale embedding (cheap, exposure-invariant)
         - ORB keypoints + binary descriptors (up to 2000 features)
    3. Pre-filter: for each image, find its top-K most similar images by
       cosine similarity of the cheap embedding. This cuts the N^2 pair space
       to roughly N*K pairs.
    4. Verify each candidate pair: match ORB descriptors with Lowe's ratio test,
       fit a homography with RANSAC. Accept the pair as "same camera angle" iff
       inliers >= 15 AND the homography maps the image corners with <2% shift
       (i.e. the transform is near-identity).
    5. Cluster via connected components on the accepted-pair graph.
 
Contract:
    Input:  /input/images/  — JPEG images from a single photoshoot (read-only)
    Output: /output/predictions.csv — grouping predictions
 
predictions.csv format:
    filename,group_id
    IMG_001.jpg,0
    IMG_002.jpg,0
    IMG_003.jpg,1
    ...
"""
 
import csv
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
 
import cv2
import numpy as np
 
# Note: we use a ThreadPoolExecutor, not ProcessPoolExecutor. OpenCV releases
# the GIL during its heavy operations (ORB detection, descriptor matching,
# RANSAC), so threads parallelize well for this workload, and threading avoids
# a landmine on macOS where fork+OpenCV deadlocks and spawn+main-module
# re-imports cause recursive worker spawning.
 
 
INPUT_DIR = Path("/input/images")
OUTPUT_DIR = Path("/output")
SUPPORTED = {".jpg", ".jpeg", ".png"}
 
# -------------------- Algorithm configuration --------------------
 
MAX_DIM = 768                     # Resize longest side to this. Was 1024; reduced for
                                  # throughput on large test sets. At 768 we still have
                                  # plenty of resolution for ORB keypoints and homography
                                  # estimation, while all per-pixel ops run ~1.8x faster.
EMBED_SIZE = 32                   # CLAHE embedding is EMBED_SIZE x EMBED_SIZE, flattened
CLAHE_CLIP = 4.0
CLAHE_TILE = 8
 
ORB_N_FEATURES = 1500             # Was 2000; reduced for faster descriptor matching.
                                  # 1500 still gives dense coverage of a real-estate
                                  # photo and leaves us plenty of headroom above the
                                  # MIN_INLIERS=15 threshold.
LOWE_RATIO = 0.75
RANSAC_THRESH = 5.0               # RANSAC reprojection threshold in pixels
 
MIN_INLIERS = 15                  # Minimum RANSAC inliers to consider a pair
STRICT_SHIFT_PCT = 2.0            # Strict corner-shift threshold for borderline pairs
STRONG_INLIERS = 30               # Above this many inliers, we allow larger shifts.
                                  # Was 50; lowered for v3 to catch more moderate-strength
                                  # in-group pairs (typical bracket-round shifts of 5-15%
                                  # with 30-49 inliers were being sent to the strict 2%
                                  # branch and rejected).
STRONG_SHIFT_PCT = 20.0           # Relaxed shift threshold when inliers are strong.
                                  # Real-world shoots often have minor tripod nudges
                                  # between bracket batches; shifts of 5-15% with
                                  # 100+ inliers are still legitimately the same angle.
                                  # Out-of-group pairs reliably have shifts >=35%.
 
TOP_K = 20                        # Number of prefilter neighbors per image. Sized
                                  # to cover the typical largest group while keeping
                                  # verification work bounded. Transitive clustering
                                  # helps us catch groupmates beyond K via chains.
 
N_WORKERS = max(1, os.cpu_count() or 8)
 
 
def group_images(image_paths: list[str]) -> list[list[str]]:
    """
    Group images by camera angle.
 
    Args:
        image_paths: List of absolute file paths to images.
 
    Returns:
        List of groups. Each group is a list of filenames (basenames only).
    """
    if not image_paths:
        return []
 
    N = len(image_paths)
 
    # Stage 1: extract features in parallel using threads.
    # OpenCV releases the GIL for its heavy ops, so threads parallelize well.
    print(f"Extracting features on {N_WORKERS} worker threads...", flush=True)
    features = {}      # fname -> (kp_xy, des, shape)
    embeddings = {}    # fname -> embedding vector
 
    t0 = time.time()
    last_report = t0
    done = 0
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        for fname, emb, kp_xy, des, shape in ex.map(_extract_features, image_paths):
            done += 1
            if emb is not None:
                features[fname] = (kp_xy, des, shape)
                embeddings[fname] = emb
            now = time.time()
            if now - last_report >= 5.0 or done == N:
                rate = done / max(now - t0, 1e-6)
                eta = (N - done) / max(rate, 1e-6)
                print(f"  [{now - t0:5.1f}s] features {done}/{N}  "
                      f"({rate:.1f}/s, ETA {eta:.0f}s)", flush=True)
                last_report = now
    fnames = sorted(embeddings.keys())
    print(f"  Got features for {len(fnames)}/{N} images in {time.time()-t0:.1f}s",
          flush=True)
 
    if not fnames:
        # Everything failed to load; fall back to singletons
        return [[os.path.basename(p)] for p in image_paths]
 
    # Stage 2: pre-filter to top-K neighbors per image
    candidate_pairs = _compute_candidate_pairs(fnames, embeddings)
    print(f"  Pre-filter: {len(candidate_pairs)} candidate pairs "
          f"(vs {len(fnames)*(len(fnames)-1)//2} all-pairs)", flush=True)
 
    # Stage 3: verify each candidate pair in parallel
    accepted_edges = []
    if candidate_pairs:
        print(f"Verifying {len(candidate_pairs)} pairs...", flush=True)
        # Thread workers share module state, so just set _FEATURES directly.
        global _FEATURES
        _FEATURES = features
        t0 = time.time()
        last_report = t0
        done = 0
        total = len(candidate_pairs)
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            for f1, f2, accept in ex.map(_verify_pair, candidate_pairs):
                done += 1
                if accept:
                    accepted_edges.append((f1, f2))
                now = time.time()
                if now - last_report >= 5.0 or done == total:
                    rate = done / max(now - t0, 1e-6)
                    eta = (total - done) / max(rate, 1e-6)
                    print(f"  [{now - t0:5.1f}s] verified {done}/{total}  "
                          f"({rate:.0f}/s, ETA {eta:.0f}s, "
                          f"{len(accepted_edges)} accepted)", flush=True)
                    last_report = now
        _FEATURES = None  # free references
        print(f"  Accepted {len(accepted_edges)} edges", flush=True)
 
    # Stage 4: connected-components clustering
    clusters = _union_find_clusters(fnames, accepted_edges)
 
    # Any image whose features failed to load gets added as its own singleton group
    seen = {f for c in clusters for f in c}
    for p in image_paths:
        name = os.path.basename(p)
        if name not in seen:
            clusters.append([name])
 
    return clusters
 
 
# -------------------- Feature extraction --------------------
 
def _load_and_preprocess(path: str):
    """Read image from disk, resize longest side to MAX_DIM, return grayscale."""
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = MAX_DIM / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
 
 
def _compute_embedding(gray: np.ndarray) -> np.ndarray:
    """Compute cheap exposure-invariant embedding for pre-filtering."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_TILE, CLAHE_TILE))
    eq = clahe.apply(gray)
    small = cv2.resize(eq, (EMBED_SIZE, EMBED_SIZE), interpolation=cv2.INTER_AREA)
    v = small.astype(np.float32).flatten()
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v
 
 
def _extract_features(path_str: str):
    """Worker: extract embedding + ORB features for one image.
 
    Returns (filename, embedding, kp_xy, descriptors, image_shape).
    cv2.KeyPoint doesn't pickle cleanly across processes, so we keep raw (x,y) floats.
    """
    fname = Path(path_str).name
    gray = _load_and_preprocess(path_str)
    if gray is None:
        return (fname, None, None, None, None)
 
    emb = _compute_embedding(gray)
 
    orb = cv2.ORB_create(nfeatures=ORB_N_FEATURES)
    kp, des = orb.detectAndCompute(gray, None)
    kp_xy = np.array([p.pt for p in kp], dtype=np.float32) if kp else np.zeros((0, 2), np.float32)
    if des is None:
        des = np.zeros((0, 32), dtype=np.uint8)
 
    return (fname, emb, kp_xy, des, gray.shape)
 
 
# -------------------- Pre-filter --------------------
 
def _compute_candidate_pairs(fnames, embeddings):
    """For each image, return pairs with its top-K nearest neighbors by cosine similarity.
 
    Computed block-wise so the N x N similarity matrix never materializes at once.
    """
    N = len(fnames)
    E = np.stack([embeddings[f] for f in fnames]).astype(np.float32)  # N x D
    BLOCK = 2000
    pairs = set()
    for i0 in range(0, N, BLOCK):
        i1 = min(i0 + BLOCK, N)
        sims = E[i0:i1] @ E.T        # (i1-i0) x N
        for local_i in range(i1 - i0):
            global_i = i0 + local_i
            sims[local_i, global_i] = -2.0  # exclude self
            if N - 1 > TOP_K:
                top_k = np.argpartition(-sims[local_i], TOP_K)[:TOP_K]
            else:
                top_k = np.arange(N)
                top_k = top_k[top_k != global_i]
            for j in top_k:
                if j == global_i:
                    continue
                a, b = (global_i, j) if global_i < j else (j, global_i)
                pairs.add((fnames[a], fnames[b]))
    return list(pairs)
 
 
# -------------------- Geometric verification --------------------
 
# Module-global features dict, set by group_images() before dispatching
# verification work to the thread pool. Thread workers share this directly —
# no pickling or initialization needed.
_FEATURES = None
 
 
def _verify_pair(pair):
    """Worker: run Lowe's ratio test + RANSAC homography on one candidate pair.
 
    Returns (f1, f2, accept_bool).
    """
    f1, f2 = pair
    kp1_xy, des1, shape1 = _FEATURES[f1]
    kp2_xy, des2, _ = _FEATURES[f2]
 
    if len(des1) < 10 or len(des2) < 10:
        return (f1, f2, False)
 
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        matches = bf.knnMatch(des1, des2, k=2)
    except cv2.error:
        return (f1, f2, False)
 
    # Lowe's ratio test
    good = []
    for mp in matches:
        if len(mp) < 2:
            continue
        m, n = mp
        if m.distance < LOWE_RATIO * n.distance:
            good.append((m.queryIdx, m.trainIdx))
    if len(good) < 10:
        return (f1, f2, False)
 
    src = np.array([kp1_xy[qi] for qi, _ in good], dtype=np.float32).reshape(-1, 1, 2)
    dst = np.array([kp2_xy[ti] for _, ti in good], dtype=np.float32).reshape(-1, 1, 2)
 
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_THRESH)
    if H is None or mask is None:
        return (f1, f2, False)
 
    inliers = int(mask.sum())
    if inliers < MIN_INLIERS:
        return (f1, f2, False)
 
    # Adaptive acceptance based on strength of geometric evidence.
    # - Strong match (many inliers): allow larger tripod shifts up to STRONG_SHIFT_PCT.
    #   This handles the case where the photographer shot multiple bracket rounds
    #   from a slightly-nudged tripod position — same angle, just small translation.
    # - Weak match: require near-identity transform (STRICT_SHIFT_PCT) to avoid
    #   false positives on visually-similar but geometrically-different scenes.
    h, w = shape1
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    try:
        warped = cv2.perspectiveTransform(corners, H)
    except cv2.error:
        return (f1, f2, False)
    shift_px = float(np.linalg.norm(warped - corners, axis=2).mean())
    shift_pct = shift_px / max(h, w) * 100.0
 
    if inliers >= STRONG_INLIERS:
        return (f1, f2, shift_pct < STRONG_SHIFT_PCT)
    else:
        return (f1, f2, shift_pct < STRICT_SHIFT_PCT)
 
 
# -------------------- Clustering --------------------
 
def _union_find_clusters(fnames, edges):
    """Connected components via union-find."""
    parent = {f: f for f in fnames}
 
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
 
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
 
    groups = defaultdict(list)
    for f in fnames:
        groups[find(f)].append(f)
    return list(groups.values())
 
 
# -------------------- Main --------------------
 
def main():
    # Print immediately — before any filesystem work — so the log always shows
    # that our container started, even if iterdir() is slow on a large dataset.
    print("=" * 60, flush=True)
    print("[solution] Container started", flush=True)
    print(f"[solution] INPUT_DIR = {INPUT_DIR}", flush=True)
    print(f"[solution] OUTPUT_DIR = {OUTPUT_DIR}", flush=True)
    print(f"[solution] cv2 version = {cv2.__version__}", flush=True)
    print(f"[solution] cpu_count = {os.cpu_count()}", flush=True)
    print("=" * 60, flush=True)
 
    t_start = time.time()
 
    # Load images
    print(f"[solution] Scanning {INPUT_DIR}...", flush=True)
    images = sorted([
        str(p) for p in INPUT_DIR.iterdir()
        if p.suffix.lower() in SUPPORTED
    ])
    print(f"[solution] Loaded {len(images)} images from {INPUT_DIR} ({time.time()-t_start:.1f}s)", flush=True)
 
    # Run grouping
    groups = group_images(images)
    print(f"[solution] Predicted {len(groups)} groups ({time.time()-t_start:.1f}s elapsed total)", flush=True)
 
    # Write predictions.csv
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "predictions.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "group_id"])
        for group_id, group in enumerate(groups):
            for filename in sorted(group):
                writer.writerow([os.path.basename(filename), group_id])
 
    print(f"[solution] Wrote {sum(len(g) for g in groups)} predictions to {out_path}", flush=True)
    print(f"[solution] Total runtime: {time.time()-t_start:.1f}s", flush=True)
 
 
if __name__ == "__main__":
    # Belt and suspenders: explicitly reconfigure stdout/stderr to line-buffered
    # and unbuffered, in case PYTHONUNBUFFERED env var didn't take effect.
    import sys
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass
    print("[solution] __main__ entry reached", flush=True)
    main()
    
