import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
TABLES = EXP / "outputs/tables"
UNIONS = EXP / "outputs/complement"

def read_mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0

def audit():
    stored = pd.read_csv(TABLES / "complement_residual.csv").set_index("image_id", verify_integrity=True)
    manifest = pd.read_csv(EXP.parent / "00_shared/manifests/table4_50.csv")
    assert len(stored) == len(manifest) == 50 and set(stored.index) == set(manifest.image_id)
    assert len(list(UNIONS.glob("*.json"))) == len(list(UNIONS.glob("*.png"))) == 50
    rows = []
    schemas = set()
    for image_id, old in stored.iterrows():
        fg_path = ROOT / "step4-samOrigin/outputs/masks" / image_id / "instance.png"
        union_path = UNIONS / f"{image_id}.png"
        meta = json.loads((UNIONS / f"{image_id}.json").read_text())
        schemas.add(tuple(sorted(meta)))
        assert meta["image_id"] == image_id and meta["residual_instances"] == old.residual_instances
        fg, union_complement = read_mask(fg_path), read_mask(union_path)
        assert fg.shape == union_complement.shape
        frame_pixels = fg.size
        comp_pixels = int((~fg).sum())
        residual_pixels = int(union_complement.sum())
        leaked_pixels = int((fg & union_complement).sum())
        frame_fraction = residual_pixels / frame_pixels
        comp_fraction = residual_pixels / comp_pixels if comp_pixels else np.nan
        stored_frame = float(old.frame_fraction)
        stored_comp = float(old.complement_fraction)
        bound_ok = residual_pixels <= comp_pixels and leaked_pixels == 0
        diag = dict(
            image_id=image_id, frame_pixels=frame_pixels, foreground_pixels=int(fg.sum()),
            complement_pixels=comp_pixels, all_instance_union_in_complement_pixels=residual_pixels,
            residual_instances_over_50pct=int(old.residual_instances), pixels_counted_in_foreground=leaked_pixels,
            residual_le_complement=bound_ok, zero_all_instance_union_pixels=residual_pixels == 0,
            zero_qualifying_instances=old.residual_instances == 0,
            stored_frame_fraction=stored_frame, audited_frame_fraction=frame_fraction,
            delta_frame_fraction=frame_fraction-stored_frame,
            stored_complement_fraction=stored_comp, audited_complement_fraction=comp_fraction,
            delta_complement_fraction=comp_fraction-stored_comp,
            qualifying_instance_union_pixels=np.nan, excess_all_instance_union_pixels=np.nan,
            qualifying_instance_status="instance_masks_not_persisted",
            stored_ratios_match=bool(np.isclose(frame_fraction, stored_frame, rtol=0, atol=1e-12)
                and np.isclose(comp_fraction, stored_comp, rtol=0, atol=1e-12, equal_nan=True)),
            foreground_mask=str(fg_path), stored_all_instance_complement_union=str(union_path),
        )
        rows.append(diag)
    assert len(schemas) == 1
    tab = pd.DataFrame(rows)
    tab.to_csv(TABLES / "complement_pixel_validation.csv", index=False, na_rep="NA")
    distribution = []
    for name in ["frame_pixels", "complement_pixels", "all_instance_union_in_complement_pixels",
                 "audited_frame_fraction", "audited_complement_fraction"]:
        s = tab[name].dropna()
        q = s.quantile([0, .25, .5, .75, 1])
        distribution.append(dict(quantity=name, n_total=50, n_valid=len(s), n_zero=int((s == 0).sum()),
                                 min=q[0], q1=q[.25], median=q[.5], q3=q[.75], max=q[1], mean=s.mean()))
    pd.DataFrame(distribution).to_csv(TABLES / "complement_area_distribution.csv", index=False)
    assert tab.residual_le_complement.all() and tab.stored_ratios_match.all()
    print(f"Checked {len(tab)}/50 source masks against the stored union masks.")
    print("Persisted JSON fields:", ", ".join(next(iter(schemas))))

