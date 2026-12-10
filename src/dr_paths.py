"""Every folder location of the project, in one place.

Layout (project root = the folder that contains run_all.py):
    data/                       brset_diabetic.csv, brset_diabetic_inadequate.csv, images/
    data/cache/                 resized and pre-degraded photos (rebuilt by the `cache` stage)
    weights/pretrained/         ImageNet weights of the backbones (Hugging Face cache, offline use)
    weights/trained/<pipeline>/ trained networks: <model_set>/<backbone>/fold<k>/best.pt + metrics.json
    results/                    features, predictions, summary, logs
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
IMAGES = DATA / 'images'
DIABETIC_CSV = DATA / 'brset_diabetic.csv'
INADEQUATE_CSV = DATA / 'brset_diabetic_inadequate.csv'
WEIGHTS = ROOT / 'weights'
HF_CACHE = WEIGHTS / 'pretrained'
if 'HF_HOME' not in os.environ and HF_CACHE.is_dir():
    os.environ['HF_HOME'] = str(HF_CACHE)

SMOKE = os.environ.get('DR_SMOKE') == '1'
NO_PRETRAINED = os.environ.get('DR_NO_PRETRAINED') == '1'
RESULTS = ROOT / ('results_smoke' if SMOKE else 'results')
CACHE = DATA / ('cache_smoke' if SMOKE else 'cache')
MODELS_DIR = WEIGHTS / ('trained_smoke' if SMOKE else 'trained')
FEATURES_DIR = RESULTS / 'features'
PREDICTIONS_DIR = RESULTS / 'predictions'
SUMMARY_DIR = RESULTS / 'summary'
LOG_DIR = RESULTS / 'logs'
