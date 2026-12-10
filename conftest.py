import pathlib
import sys

# Only this repository. The architecture lives in installed packages
# (mirror-dimension, qsa-attention, necrograft, elbalor-neuron), so there
# is nothing to add to sys.path.
ROOT = pathlib.Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
