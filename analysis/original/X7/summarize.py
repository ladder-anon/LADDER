from collections import Counter
import json
from pathlib import Path
import sys

import pandas as pd
import numpy as np
from PIL import Image
EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
sys.path.insert(0,str(ROOT/'paper_versions/02_i2t2i_semantic_reconstruction/scripts'))
from analyze_prior_metric_transfers import phrase_tokens, phrases_match

output=EXP/'outputs/tables'
source=ROOT/'step4-samOrigin/outputs/masks'
records=[]
count=Counter()
for p in sorted(source.glob('*/metadata.json')):
    data=json.loads(p.read_text())
    labels=[item['phrase'] for item in data['detections']]
    phrases=data['prompt'].split('. ') if data['prompt'] else []
    sent={p.rstrip('.').strip() for p in phrases}
    count['source_images']+=1
    count['no_consensus_list']+=not data['voted_objects']
    count['nonempty_consensus_no_detection']+=bool(data['voted_objects']) and not data['num_detections']
    for item in data['voted_objects']:
        raw=item['object']
        requested=raw in sent
        detected=requested and any(phrases_match(phrase_tokens(raw),phrase_tokens(label)) for label in labels)
        records.append(dict(image_id=p.parent.name,object=raw,normalized=item['normalized_object'],prompted=requested,
                            box_label_matched=detected,box_labels=json.dumps(labels,ensure_ascii=False)))
check=pd.DataFrame(records)
check.to_csv(output/'consensus_detection_historical_matcher.csv',index=False)
clusters=pd.read_csv(output/'synonym_candidates.csv')
complement=pd.read_csv(output/'complement_residual.csv')
absent=check[check.prompted & ~check.box_label_matched]
summary=dict(count,consensus_objects=len(check),consensus_objects_in_detector_prompt=int(check.prompted.sum()),
             consensus_no_box_label_match=len(absent),images_with_no_box_label_match=absent.image_id.nunique(),
             candidate_synonym_clusters=int(clusters.candidate_missed_consensus.sum()),
             images_with_candidate_synonym_clusters=clusters[clusters.candidate_missed_consensus].image_id.nunique(),
             complement_images=len(complement),complement_valid_fraction=int(complement.complement_fraction.notna().sum()),
             complement_with_residual_objects=int((complement.residual_instances>0).sum()),
             complement_residual_objects=int(complement.residual_instances.sum()),
             complement_median_fraction_frame=float(complement.frame_fraction.median()),
             complement_median_fraction_complement=float(complement.complement_fraction.median()))
(output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
