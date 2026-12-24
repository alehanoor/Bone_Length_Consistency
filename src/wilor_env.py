"""Import this FIRST in every WiLoR script. Fixes the known version problems and loads the model."""
# os, sys, inspect, types: used for the compatibility fixes.
import os, sys, inspect, types
# numpy.
import numpy as np
# Compatibility fixes: WiLoR and its packages were written for older library versions.
# New PyTorch refuses to load old checkpoints unless this is set.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")     # new PyTorch refuses old checkpoints otherwise
# On Linux (Kaggle):
if sys.platform.startswith("linux"):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")              # headless servers (Kaggle)
# Old numpy names that the 'chumpy' package still uses:
for _n, _t in dict(bool=bool, int=int, float=float, complex=complex, object=object, unicode=str, str=str).items():
    # missing in new numpy?
    if not hasattr(np, _n):
        # add them back.
        setattr(np, _n, _t)                                        # old 'chumpy' needs these numpy names
# Old Python function name that a package still uses:
if not hasattr(inspect, "getargspec"):
    # point it to the new one.
    inspect.getargspec = inspect.getfullargspec


# Load the pretrained WiLoR model; with a fine-tuned checkpoint, replace the trainable layers.
def load_model(wilor_dir, finetuned=None, device="cuda"):
    """Load WiLoR (no renderer). Run with the WiLoR repo folder as wilor_dir."""
    # Absolute path.
    wilor_dir = os.path.abspath(wilor_dir)
    # WiLoR expects to run inside its own folder.
    os.chdir(wilor_dir)
    # So that 'import wilor' works.
    sys.path.insert(0, wilor_dir)
    # PyTorch.
    import torch
    # WiLoR's config reader.
    from wilor.configs import get_config
    # The WiLoR model class.
    from wilor.models import WiLoR
    # Read WiLoR's settings.
    cfg = get_config("./pretrained_models/model_config.yaml", update_cachedir=True)
    # Allow changes to the settings.
    cfg.defrost()
    # Hand crops of 192 x 256.
    cfg.MODEL.BBOX_SHAPE = [192, 256]
    # Pretrained backbone weights are not needed (the full checkpoint has them).
    if "PRETRAINED_WEIGHTS" in cfg.MODEL.BACKBONE:
        # Remove that setting.
        cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
    # Point to the MANO hand model files:
    if "DATA_DIR" in cfg.MANO:
        # the MANO folder,
        cfg.MANO.DATA_DIR = cfg.MANO.MODEL_PATH = "./mano_data/"
        # and its mean parameters.
        cfg.MANO.MEAN_PARAMS = "./mano_data/mano_mean_params.npz"
    # Lock the settings.
    cfg.freeze()
    # Load WiLoR's pretrained weights (without the 3D renderer).
    model = WiLoR.load_from_checkpoint("./pretrained_models/wilor_final.ckpt", strict=False, cfg=cfg, init_renderer=False)
    # Fine-tuned checkpoint given?
    if finetuned:
        # Load our trained layers.
        sd = torch.load(finetuned, map_location="cpu", weights_only=False)["trainable"]
        # Put them into the model and report any mismatch.
        print("loading fine-tuned weights:", model.load_state_dict(sd, strict=False).unexpected_keys[:3], "(empty list = good)")
    # Move to the device, inference mode; return model and settings.
    return model.to(device).eval(), cfg
