import csv
from pathlib import Path

MET = ['clip_I_G_global','dino_I_G_global','lpips_I_G_global_quality']
NAMES = ['CLIP','DINOv2','LPIPS-Q']
KEY = ['image_id','encoder_name','decoder_name','prompt_level']
HUMAN = Path('annotations/Annotator_A_calibration.csv')
JUDGE = {
    'judge_calibration_1200': (Path('judges/calibration_tasks.csv'), Path('judges/calibration_results.csv')),
    'judge_crosslevel_6400': (Path('judges/crosslevel_tasks.csv'), Path('judges/crosslevel_results.csv')),
}
def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))
