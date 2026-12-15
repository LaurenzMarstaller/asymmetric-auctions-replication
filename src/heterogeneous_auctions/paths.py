from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PACKAGE_ROOT.parent
REPO_ROOT = SRC_ROOT.parent
STYLE_MPLSTYLE_PATH = REPO_ROOT / "style.mplstyle"
DEFAULT_VIEWER_OUTPUT_DIR = REPO_ROOT / "outputs" / "viewer"
VIEWER_TEMPLATE_PATH = PACKAGE_ROOT / "viewer" / "index.html"
