"""SWaC: a SMART-G wrapper for CloudCT.

Define a scene in the playground window, simulate it with SMART-G on BOMEX clouds (`swac simulate`), and
process the raw results into images (the processing window, or `swac process`). See docs/SWAC_PIPELINES.pdf.
"""

import os as _os

from swac import paths as _paths

__version__ = "0.1.0"

# SMART-G reads where its auxiliary data is from this variable when it is imported, and fails without it.
# An existing value wins; otherwise SWaC's default folder (see paths.auxdata_dir()).
_os.environ.setdefault("SMARTG_DIR_AUXDATA", str(_paths.auxdata_dir()))
