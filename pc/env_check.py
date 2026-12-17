"""Runtime validation for the PC machine-learning environment.

The pinned dependencies in pc/requirements.txt combine packages requiring
Python >= 3.11 (scikit-learn==1.9.1, scipy==1.17.1, matplotlib==3.11.2) with
packages whose prebuilt wheels stop at Python 3.12 (mediapipe==0.10.21 with the
legacy mp.solutions API, numpy==1.26.4). Keep this module stdlib-only so unit
tests can import and verify it under any Python interpreter.
"""

import importlib
import sys

SUPPORTED_MIN_MINOR = (3, 11)
SUPPORTED_MAX_EXCLUSIVE = (3, 13)

_SETUP_HINT = (
    "Activate the Python 3.12 virtual environment in JetBotGesta/ first:\n"
    "  uv venv .venv && uv pip install -r pc/requirements.txt\n"
    "  source .venv/bin/activate          # Linux / macOS\n"
    "  .venv\\Scripts\\activate             # Windows"
)


def check_pc_ml_environment(
    required_modules=("cv2", "joblib", "mediapipe", "numpy", "sklearn"),
    version_info=None,
    executable=None,
    import_module=importlib.import_module,
):
    """Validate Python version (3.11-3.12) and required ML modules for PC scripts."""
    current = tuple(sys.version_info[:3]) if version_info is None else tuple(version_info[:3])
    exe = sys.executable if executable is None else executable
    major_minor = current[:2]

    if not (SUPPORTED_MIN_MINOR <= major_minor < SUPPORTED_MAX_EXCLUSIVE):
        ver_str = "{0}.{1}.{2}".format(current[0], current[1], current[2])
        raise RuntimeError(
            "Unsupported Python {0} ({1}). The PC MediaPipe/scikit-learn stack in "
            "pc/requirements.txt requires Python 3.12 (supported range: 3.11-3.12; "
            "Python 3.13+ is incompatible with mediapipe==0.10.21 and numpy==1.26.4).\n{2}".format(
                ver_str, exe, _SETUP_HINT
            )
        )

    loaded = {}
    missing = []
    for name in required_modules:
        try:
            loaded[name] = import_module(name)
        except ImportError:
            missing.append(name)

    if missing:
        raise RuntimeError(
            "Missing required PC package(s) [{0}] in Python interpreter {1}.\n{2}".format(
                ", ".join(missing), exe, _SETUP_HINT
            )
        )

    mp_mod = loaded.get("mediapipe")
    if mp_mod is not None and not hasattr(mp_mod, "solutions"):
        mp_ver = getattr(mp_mod, "__version__", "unknown")
        raise RuntimeError(
            "Installed mediapipe ({0}) in {1} does not provide the legacy 'mp.solutions' API "
            "(requires mediapipe==0.10.21 from pc/requirements.txt).\n{2}".format(
                mp_ver, exe, _SETUP_HINT
            )
        )

    return loaded


def ensure_pc_ml_environment(required_modules=("cv2", "joblib", "mediapipe", "numpy", "sklearn")):
    """Run check_pc_ml_environment and exit cleanly with code 1 on misconfiguration."""
    try:
        return check_pc_ml_environment(required_modules=required_modules)
    except RuntimeError as error:
        raise SystemExit("ERROR: {0}".format(error)) from None
