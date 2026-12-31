"""Compare the original CNN with a pretrained backbone, without duplicate leakage.

BUSI holds many near-identical scans. Copies found by a perceptual hash are
kept on one side of every split, and groups whose copies carry different labels
are dropped. Every image is predicted once, by a model that never saw its group.
A few cropped or marked copies escape the hash and can still cross folds.

    python evaluate_v2.py --fold 0      # one fold per process, folds 0-4
    python evaluate_v2.py --summary     # writes results_v2.json
    python evaluate_v2.py --ship        # trains BreastInsight_v2.h5
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).parent
DATA = HERE / "clean_dataset"
OUT = HERE / "v2_folds"
CLASSES = ["benign", "malignant", "normal"]
SIZE, SEED, BATCH = 224, 42, 16
# Bits out of 255. Sampled pairs up to 54 were all visibly the same scan;
# unrelated images sit near 128.
TWIN_DISTANCE = 50


def phash(path):
    small = np.asarray(Image.open(path).convert("L").resize((64, 64)), float)
    d = dctn(small, norm="ortho")[:16, :16].ravel()[1:]
    return d > np.median(d)


def group_twins(hashes, limit=TWIN_DISTANCE):
    h = np.asarray(hashes)
    return connected_components((h[:, None] != h[None]).sum(2) <= limit)[1]


def conflicting(groups, y):
    """True for every image whose twin group carries more than one label."""
    bad = [g for g in np.unique(groups) if len(set(y[groups == g])) > 1]
    return np.isin(groups, bad)


def load():
    files = [(p, i) for i, c in enumerate(CLASSES) for p in sorted((DATA / c).glob("*.png"))]
    y = np.array([i for _, i in files])
    groups = group_twins([phash(p) for p, _ in files])
    keep = ~conflicting(groups, y)
    x = np.stack([np.asarray(Image.open(p).convert("RGB").resize((SIZE, SIZE)))
                  for (p, _), k in zip(files, keep) if k])
    sizes = np.bincount(groups)
    found = {"images_with_a_twin": int(sizes[sizes > 1].sum()),
             "conflicting_groups": len(set(groups[~keep])), "dropped_conflicting_label": int((~keep).sum())}
    return x, y[keep], groups[keep], found


def split_groups(y, groups, n):
    cv = StratifiedGroupKFold(n, shuffle=True, random_state=SEED)
    return list(cv.split(np.zeros(len(y)), y, groups))


def stop(patience):
    import tensorflow as tf
    return [tf.keras.callbacks.EarlyStopping("val_loss", patience=patience, restore_best_weights=True)]


def fit_original(x, y, tr, va):
    """Same layers, optimizer, loss and early stopping as the shipped BreastInsight.h5."""
    import tensorflow as tf
    L = tf.keras.layers
    m = tf.keras.Sequential([
        L.Input((SIZE, SIZE, 3)), L.Rescaling(1 / 255),
        L.Conv2D(16, 3, padding="same", activation="relu"), L.MaxPooling2D(),
        L.Conv2D(32, 3, padding="same", activation="relu"), L.MaxPooling2D(),
        L.Conv2D(64, 3, padding="same", activation="relu"), L.MaxPooling2D(),
        L.Dropout(0.5), L.Flatten(), L.Dense(128, activation="relu"), L.Dense(3)])
    m.compile("adam", tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    m.fit(x[tr], y[tr], validation_data=(x[va], y[va]), epochs=100, batch_size=32, callbacks=stop(10), verbose=2)
    return m


def fit_pretrained(x, y, tr, va):
    """Takes raw 0-255 pixels and returns logits, like the shipped model, so app.py works with both."""
    import tensorflow as tf
    L = tf.keras.layers
    base = tf.keras.applications.EfficientNetV2B0(include_top=False, pooling="avg", input_shape=(SIZE, SIZE, 3))
    base.trainable = False
    inp = L.Input((SIZE, SIZE, 3))
    h = L.RandomFlip("horizontal")(inp)
    h = L.RandomTranslation(0.05, 0.05)(h)
    out = L.Dense(3)(L.Dropout(0.3)(base(h, training=False)))
    m = tf.keras.Model(inp, out)
    counts = np.bincount(y[tr], minlength=3)
    weights = {i: len(tr) / (3 * n) for i, n in enumerate(counts)}
    # Same weights on validation, so early stopping watches the loss being trained.
    val = (x[va], y[va], np.array([weights[i] for i in y[va]]))

    def fit(lr, epochs, patience):
        m.compile(tf.keras.optimizers.Adam(lr), tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
        m.fit(x[tr], y[tr], validation_data=val, epochs=epochs, batch_size=BATCH,
              class_weight=weights, callbacks=stop(patience), verbose=2)

    fit(1e-3, 15, 4)
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith(("block5", "block6", "top")) and not isinstance(layer, L.BatchNormalization)
    fit(1e-4, 20, 5)
    return m


def run_fold(k):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    x, y, groups, _ = load()
    rest, te = split_groups(y, groups, 5)[k]
    a, b = split_groups(y[rest], groups[rest], 6)[0]
    tr, va = rest[a], rest[b]
    assert not set(groups[te]) & set(groups[rest]) and not set(groups[tr]) & set(groups[va])
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"{k}.npz", test=te, y=y[te],
             original=fit_original(x, y, tr, va).predict(x[te], verbose=0),
             pretrained=fit_pretrained(x, y, tr, va).predict(x[te], verbose=0))


def score(y, pred):
    r = recall_score(y, pred, average=None, labels=[0, 1, 2])
    return {"accuracy": float((y == pred).mean()), "macro_recall": float(r.mean()),
            **{f"{c}_recall": float(v) for c, v in zip(CLASSES, r)}}


def summary():
    folds = [np.load(OUT / f"{k}.npz") for k in range(5)]
    _, y_all, groups, found = load()
    idx = np.concatenate([f["test"] for f in folds])
    assert sorted(idx) == list(range(len(y_all)))
    y, g = y_all[idx], groups[idx]
    pred = {m: np.concatenate([f[m] for f in folds]).argmax(1) for m in ("original", "pretrained")}
    # Resample whole twin groups: copies of one scan are not independent.
    members = [np.where(g == u)[0] for u in np.unique(g)]
    rng = np.random.default_rng(SEED)
    boots = [np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))]) for _ in range(2000)]
    ci = lambda v: [float(q) for q in np.percentile(v, [2.5, 97.5])]
    result = {"images": len(y), **found, "twin_groups": len(members),
              "majority_baseline_accuracy": float(np.bincount(y).max() / len(y))}
    samples = {}
    for m, p in pred.items():
        samples[m] = [score(y[b], p[b]) for b in boots]
        s = score(y, p)
        result[m] = {**s, "ci95": {n: ci([t[n] for t in samples[m]]) for n in s},
                     "confusion_matrix": confusion_matrix(y, p).tolist()}
    result["gain_ci95"] = {n: ci([a[n] - b[n] for a, b in zip(samples["pretrained"], samples["original"])])
                           for n in samples["original"][0]}
    (HERE / "results_v2.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def ship():
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    x, y, groups, _ = load()
    tr, va = split_groups(y, groups, 6)[0]
    fit_pretrained(x, y, tr, va).save(HERE / "BreastInsight_v2.h5", include_optimizer=False)


def demo():
    a = np.zeros(255, bool)
    b, c = a.copy(), a.copy()
    b[:TWIN_DISTANCE] = True
    c[TWIN_DISTANCE:] = True
    g = group_twins([a, b, c])
    assert g[0] == g[1] != g[2]
    assert conflicting(np.array([0, 0, 1]), np.array([0, 1, 1])).tolist() == [True, True, False]


if __name__ == "__main__":
    demo()
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--ship", action="store_true")
    args = ap.parse_args()
    if args.fold is not None:
        run_fold(args.fold)
    elif args.summary:
        summary()
    elif args.ship:
        ship()
