from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def feature_importance_report(
    importances: np.ndarray,
    feature_names: List[str],
    output_dir: Path,
    top_n: int = 20,
    show: bool = False,
) -> pd.DataFrame:
    """Save feature importance CSV and bar chart, return the full DataFrame."""
    fi = pd.DataFrame({"feature": feature_names, "importance": importances})
    fi = fi.sort_values("importance", ascending=False)
    fi.to_csv(output_dir / "feature_importance.csv", index=False)

    top = fi.head(top_n)[::-1]
    plt.figure(figsize=(8, 10))
    plt.barh(top["feature"], top["importance"])
    plt.title(f"Top {top_n} Feature Importances (RandomForest)")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance_top20.png", dpi=200)
    if show:
        plt.show()
    else:
        plt.close()

    return fi
