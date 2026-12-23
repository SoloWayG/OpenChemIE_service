from __future__ import annotations

import base64
import logging

logger = logging.getLogger(__name__)


def build_docking_visualization_b64(
    receptor_pdb_text: str, docked_pdbqt_text: str
) -> str | None:
    """Render an interactive 3Dmol HTML viewer in memory and return UTF-8 base64 string."""
    if not receptor_pdb_text or not docked_pdbqt_text:
        return None
    try:
        import py3Dmol

        viewer = py3Dmol.view(width=640, height=420)
        viewer.addModel(receptor_pdb_text, "pdb")
        viewer.setStyle({"model": 0}, {"cartoon": {"color": "spectrum"}})
        viewer.addModel(docked_pdbqt_text, "pdbqt")
        viewer.setStyle({"model": 1}, {"stick": {"colorscheme": "cyanCarbon"}})
        viewer.zoomTo({"model": 1})
        html = viewer._make_html()
        return base64.b64encode(html.encode("utf-8")).decode("ascii")
    except Exception as exc:
        logger.warning("Visualization generation failed: %s", exc)
        return None
