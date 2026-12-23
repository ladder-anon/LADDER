import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from preflight import CONTROL, GENERATORS, METRICS, ROOT, RUN, SOURCE, read_csv, require, write_csv
from run_generation import append, load_metadata

sys.path.insert(0,str(ROOT/"step6-evaluate"))
from evaluate_generation_metrics import ClipMetric, DinoMetric, LpipsMetric

NA="NA"
METRIC_NAMES=dict(zip(METRICS,("CLIP","DINOv2","LPIPS-Q")))


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def scorer():
    clip=ClipMetric("openai/clip-vit-large-patch14","cuda",True,True,20)
    dino=DinoMetric("facebook/dinov2-base","cuda",True,224,True,20)
    lpips=LpipsMetric("alex","cuda",224)

    def score(rows):
        a=[rgb(r["source_image_path"]) for r in rows]
        b=[rgb(r["output_path"]) for r in rows]
        c=clip.compute([r["prompt_text"] for r in rows],a,b)[0]
        d=dino.compute(a,b)
        p=lpips.compute(a,b)
        return [dict(zip(METRICS,(s,t,1-u))) for s,t,u in zip(c,d,p)]
    return score


def evaluate(rows,score,journal):
    results={}
    if journal.exists():
        results={r["key"]:r for r in map(json.loads,journal.read_text().splitlines()) if r["status"]=="success"}
    pending=[r for r in rows if r["key"] not in results]
    for start in range(0,len(pending),8):
        batch=pending[start:start+8]
        try:
            values=score(batch)
        except Exception:
            values=[]
            for row in batch:
                try:
                    values.append(score([row])[0])
                except Exception as error:
                    values.append(error)
        for row,value in zip(batch,values,strict=True):
            valid=isinstance(value,dict) and all(math.isfinite(v) for v in value.values())
            item=dict(key=row["key"],status="success" if valid else "failed",
                      metrics=value if valid else dict.fromkeys(METRICS,NA),error="" if valid else repr(value))
            results[row["key"]]=item
            append(journal,item)
        if start%200==0 or start+len(batch)==len(pending):
            print(f"{journal.name}: {start+len(batch)}/{len(pending)} pending",flush=True)
    return results


def historical_inputs(sources):
    caption={(r["image_id"],r["encoder_name"]):r for r in read_csv(CONTROL/"control_trunc_texts.csv")}
    fields={"L3":"l3_text","L4":"l4_text","truncated_L4":"truncated_l4_text"}
    result=[]
    for r in read_csv(CONTROL/"control_scores.csv"):
        if r["condition"] not in fields:
            continue
        key=(r["image_id"],r["encoder_name"])
        result.append(dict(**r, key="|".join((*key,r["decoder_name"],r["condition"])),
                           prompt_text=caption[key][fields[r["condition"]]],source_image_path=sources[key[0]],
                           output_path=r["image_path"]))
    require(len(result)==2400, "Historical validation requires 2400 original Table 4 images")
    return result


def check_history(rows, scored):
    output=[]
    for r in rows:
        score=scored[r["key"]]
        for metric,name in METRIC_NAMES.items():
            old=float(r[metric])
            new=score["metrics"][metric]
            output.append(dict(source_image_id=r["image_id"],describer=r["encoder_name"],generator=r["decoder_name"],
                               condition=r["condition"],metric_name=name,metric_direction="higher_is_better",
                               historical_metric=old,recomputed_metric=new,delta=NA if new==NA else new-old,
                               evaluation_status=score["status"],historical_path=r["output_path"],error=score["error"]))
    write_csv(RUN/"analysis/evaluation_consistency_check.csv",output)
    if any(r["evaluation_status"]=="failed" for r in output):
        print("Historical scoring check contains failures; see evaluation_consistency_check.csv.",flush=True)


def expand(jobs, generated, scored):
    maps={r["job_id"]:r for r in read_csv(RUN/"manifests/duplicate_condition_mapping.csv")}
    output=[]
    for job in jobs:
        job_id=job["job_id"]
        cfg=json.loads(job["logical_conditions_json"])["logical_conditions"]
        if job_id in maps:
            m=maps[job_id]
            require([(r["logical_record_id"],r["level"]) for r in cfg]==[
                (m["ladder_logical_record_id"],m["ladder_level"]),
                (m["progressive_logical_record_id"],m["progressive_level"])], f"Wrong endpoint {job_id}")
        record=generated.get(job_id)
        metric=scored.get(job_id)
        valid=metric is not None and metric["status"]=="success"
        for condition in cfg:
            output.append(dict(**condition, **{k:job[k] for k in ("job_id","is_shared_endpoint","source_image_id",
                               "describer","generator","word_count","character_count","sentence_count","output_path")},
                               output_sha256=record["output_sha256"] if record else NA,
                               generation_status="success" if record else "failed",
                               evaluation_status=metric["status"] if metric else "skipped_due_to_generation_failure",
                               metric_status="valid" if valid else "missing",metric_direction="higher_is_better",
                               **(metric["metrics"] if metric else dict.fromkeys(METRICS,NA))))
    require(len(output)==len({r["logical_record_id"] for r in output})==8776, "Logical expansion mismatch")
    write_csv(RUN/"analysis/per_image_metrics.csv",output)
    print(f"actual_logical_rows={len(output)}; valid_metric_rows={sum(r['metric_status']=='valid' for r in output)}",flush=True)
    return output


def reproducibility(logical, historical, jobs):
    keyed={(r["source_image_id"],r["describer"],r["generator"],r["level"]):r for r in logical}
    prefixes={(r["source_image_id"],r["describer"],r["generator"],r["prompt_text"]):r
              for r in jobs if r["group"]=="progressive_prefix"}
    matched=defaultdict(list)
    output=[]
    def result(scope,g,level,metric,old,new,delta,**fields):
        return dict(comparison_type=scope,generator=g,level=level,metric_name=METRIC_NAMES[metric],
                    metric_direction="higher_is_better",source_image_id=fields.get("image",""),
                    describer=fields.get("describer",""),historical_metric=old,rc1_metric=new,delta=delta,
                    historical_sd=fields.get("old_sd",""),rc1_sd=fields.get("new_sd",""),
                    delta_sd=fields.get("delta_sd",""),historical_n=fields.get("old_n",1),rc1_n=fields.get("new_n",1),
                    reference_environment="unknown (cross-environment)" if "main_grid" in scope else "ComfyUI 0.37.0",
                    reference_source=fields["reference"],
                    note=fields.get("note","") + (" Qwen-Image variability is reported separately." if g=="qwen" else ""))
    for r in historical:
        key=(r["image_id"],r["encoder_name"],r["decoder_name"])
        condition=r["condition"]
        if condition=="truncated_L4":
            prefix=prefixes.get((*key,r["prompt_text"]))
            if prefix is None:
                endpoint=next((j for j in jobs if j["is_shared_endpoint"]=="True"
                               and (j["source_image_id"],j["describer"],j["generator"])==key),None)
                prefix=endpoint if endpoint and endpoint["prompt_text"]==r["prompt_text"] else None
            current=keyed[(*key,prefix["level"])] if prefix else None
        else:
            current=keyed[(*key,condition)]
        for m in METRICS:
            old=float(r[m])
            new=current[m] if current else NA
            scope="table4_same_batch_imagewise" if current else "not_directly_comparable"
            delta=new-old if new!=NA else NA
            output.append(result(scope,key[2],condition,m,old,new,delta,image=key[0],describer=key[1],
                                 reference=r["output_path"],note="" if current else "No exact RC1 prompt match."))
            if delta!=NA:
                matched[key[2],condition,m].append((old,new,delta))
    for (g,level,m), rows in sorted(matched.items()):
        a,b,d=map(list,zip(*rows))
        output.append(result("table4_same_batch_summary",g,level,m,statistics.mean(a),statistics.mean(b),statistics.mean(d),
                             old_sd=sd(a),new_sd=sd(b),delta_sd=sd(d),old_n=len(a),new_n=len(b),
                             reference=str(CONTROL/"control_scores.csv")))
    history=read_csv(SOURCE/"reconstruction_metrics.csv")
    ids={r["source_image_id"] for r in logical}
    for g in GENERATORS:
        for level in ("L1","L2"):
            old=[r for r in history if r["image_id"] in ids and r["decoder_name"]==g and r["prompt_level"]==level]
            new=[r for r in logical if r["generator"]==g and r["level"]==level and r["metric_status"]=="valid"]
            for m in METRICS:
                a=[float(r[m]) for r in old]
                b=[r[m] for r in new]
                output.append(result("main_grid_cross_environment_mean",g,level,m,statistics.mean(a),statistics.mean(b) if b else NA,
                                     statistics.mean(b)-statistics.mean(a) if b else NA,old_sd=sd(a),new_sd=sd(b),
                                     old_n=len(a),new_n=len(b),reference=str(SOURCE/"reconstruction_metrics.csv")))
    write_csv(RUN/"analysis/generation_reproducibility_check.csv",output)


def sd(values):
    return statistics.stdev(values) if len(values)>1 else NA


def main():
    sources={r["image_id"]:r["source_image_path"] for r in read_csv(RUN/"manifests/table4_50_sources.csv")}
    jobs=read_csv(RUN/"manifests/generation_jobs.csv")
    generated=load_metadata()
    score=scorer()
    historical=historical_inputs(sources)
    check_history(historical,evaluate(historical,score,RUN/"runtime/historical_scores.jsonl"))
    rows=[dict(**r,key=r["job_id"],source_image_path=sources[r["source_image_id"]]) for r in jobs if r["job_id"] in generated]
    scored=evaluate(rows,score,RUN/"runtime/rc1_scores.jsonl")
    logical=expand(jobs,generated,scored)
    reproducibility(logical,historical,jobs)
    if any(r["metric_status"]=="missing" for r in logical):
        print("Some metric rows are missing; they are kept in the table.",flush=True)


if __name__=="__main__":
    main()
