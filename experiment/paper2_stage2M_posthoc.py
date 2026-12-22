"""Stage 2M, post hoc and descriptive: where does the wrong recruitment order come from?

  .venv/bin/python -m experiment.paper2_stage2M_posthoc

Splits the pre-registered order index (A10) into motor neurons that the included
afferents contact directly (whose afferent input stage 2M equalised) and those
reached only through interneurons. Uses the saved calibration maxima of A8
(kappa only) and stage 2M; no new simulation. Not pre-registered: it changes no
verdict.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiment.paper2_stage2M_calibrate import order_indices_from_audit
from flybrain.authors_mcns import load_authors_wtable

OUT = Path("docs/papers/data/stage2M_posthoc_order.json")


def main() -> dict:
    doc = json.loads(Path("data/paper2/stage2M_frozen.json").read_text())
    size = load_authors_wtable()["size"].to_numpy(dtype=float)
    contacted = {r["row"] for r in doc["factor_table"]["rows"] if r["n_j"] > 0}
    cells, result = doc["calibration"]["cells"], {}
    for name, path in (("A8, kappa only", doc["a8_reference"]["source"]), ("2M, equal current", doc["calibration"]["audit_file"])):
        z = np.load(path, allow_pickle=False)
        rows = z["mn_rows"]
        direct = np.array([int(r) in contacted for r in rows])
        for group, mask in (("all", np.ones(len(rows), bool)), ("direct contact", direct), ("interneurons only", ~direct)):
            o = order_indices_from_audit(z["keys"], z["values"][:, mask], rows[mask], {int(r): size[int(r)] for r in rows}, doc["grid"], cells)
            result[f"{name} | {group}"] = {c: {"O": round(o[c]["O"], 3), "n_recruited": o[c]["n_recruited"], "n_mn": o[c]["n_mn"]} for c in cells}
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    for k, v in result.items():
        print(f"{k:38s}", "  ".join(f"{x['O']:+.2f} ({x['n_recruited']}/{x['n_mn']})" for x in v.values()))
    return result


if __name__ == "__main__":
    main()
