import copy
import fcntl
import hashlib
import io
import json
import sys
import time
import urllib.error
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from preflight import RC,workflow_for,GENERATORS, RUN, STEP3, read_csv, require, sha, write_csv

sys.path.insert(0, str(STEP3))
import run_generate as comfy

URL = "http://local-runtime.invalid"
METADATA = RUN / "metadata/generated_images.jsonl"
ERRORS = RUN / "metadata/generation_errors.jsonl"


def now():
    return datetime.now(timezone.utc).isoformat()


def append(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        import os
        os.fsync(stream.fileno())


def load_metadata():
    records = {}
    if METADATA.exists():
        with METADATA.open("rb+") as fp:
            buf=fp.read()
            last=buf.rfind(b"\n")+1
            if last<len(buf):
                (RUN/f"logs/torn_{time.time_ns()}.bin").write_bytes(buf[last:])
                fp.truncate(last)
        for line in buf[:last].decode().splitlines():
            row = json.loads(line)
            require(row["job_id"] not in records, f"Duplicate metadata: {row['job_id']}")
            records[row["job_id"]] = row
    return records


def verify_image(data, workflow, size):
    with Image.open(io.BytesIO(data)) as image:
        require(image.format == "PNG" and image.size == size,
                f"Unexpected output: {image.format}, {image.size}, expected PNG {size}")
        require(json.loads(image.info["prompt"]) == workflow, "Saved PNG workflow or prompt disagrees with submitted graph")
        image.load()


def get_result(prompt_id, workflow):
    history_url = f"{URL}/history/{prompt_id}"
    history = comfy.http_json(history_url, timeout=15).get(prompt_id)
    if history is None:
        queue = comfy.http_json(f"{URL}/queue", timeout=15)
        if prompt_id not in {item[1] for k in ("queue_running", "queue_pending") for item in queue[k]}:
            history = comfy.http_json(history_url, timeout=15).get(prompt_id)
            if history is None:
                response = comfy.http_json(f"{URL}/prompt", method="POST", timeout=120,
                                           payload={"prompt":workflow,"prompt_id":prompt_id,"client_id":"x4b"})
                require(response.get("prompt_id")==prompt_id, f"Unexpected prompt acknowledgement {response}")
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if history is not None:
            status = history["status"]
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error: {status}")
            if status.get("completed"):
                return history
        time.sleep(0.7)
        history = comfy.http_json(history_url, timeout=15).get(prompt_id)
    raise TimeoutError(f"Still waiting for prompt {prompt_id}; rerun to resume this prompt")


def run_job(row, config, template):
    job_id = row["job_id"]
    workflow = workflow_for(row, template, config)
    destination = Path(row["output_path"])
    require(destination.is_relative_to(RUN/"generated") and row["seed"] in ("2026","2027","2028"), f"Invalid job {job_id}")
    job_directory = RUN / "runtime" / "jobs"
    job_directory.mkdir(exist_ok=True)
    progress = job_directory / f"{job_id}.json"
    if progress.exists():
        state = json.loads(progress.read_text())
    else:
        require(not destination.exists(), f"Image exists without RC1 queue provenance: {destination}")
        state = dict(prompt_id=str(uuid.uuid4()), queued_at=now(), start_epoch=time.time())
        temporary = progress.with_suffix(".tmp")
        temporary.write_text(json.dumps(state))
        temporary.replace(progress)
    started = state["start_epoch"]
    prompt_id = state["prompt_id"]
    if destination.exists():
        data = destination.read_bytes()
        verify_image(data, workflow, tuple(config["size"]))
        elapsed = destination.stat().st_mtime - started
    else:
        task = get_result(prompt_id, workflow)
        output = comfy.choose_output_node(workflow)
        images = task["outputs"].get(output, {}).get("images", [])
        require(len(images)==1, f"Expected one image from output node {output}")
        data = comfy.download_generated_image(URL, images[0], 120)
        verify_image(data, workflow, tuple(config["size"]))
        elapsed = time.time()-started
        destination.parent.mkdir(parents=True, exist_ok=True)
        pending_path = destination.with_suffix(".png.part")
        pending_path.write_bytes(data)
        import os
        with pending_path.open("rb") as fp:
            os.fsync(fp.fileno())
        pending_path.replace(destination)
    return {**row, "status":"success", "prompt_id":prompt_id, "queued_at":state["queued_at"],
            "runtime":round(elapsed,3), "generation_timestamp":datetime.fromtimestamp(
                destination.stat().st_mtime,timezone.utc).isoformat(),
            "output_sha256":hashlib.sha256(data).hexdigest()}


def verify_service(templates):
    stats = comfy.http_json(f"{URL}/system_stats", timeout=15)
    require(stats["system"]["comfyui_version"]=="0.37.0", "Unexpected server version")
    nodes = comfy.http_json(f"{URL}/object_info", timeout=60)
    missing={node["class_type"] for graph in templates.values() for node in graph.values()} - nodes.keys()
    require(not missing, f"Missing workflow nodes: {sorted(missing)}")


def scheduled_jobs(jobs, done):
    journal = RUN / "runtime/jobs"
    inflight = [row for row in jobs if row["job_id"] not in done
                and (journal / f"{row['job_id']}.json").is_file()]
    require(len(inflight) <= 1, "Multiple unresolved generation requests; reconcile before scheduling")
    by_generator = {generator: [] for generator in GENERATORS}
    for row in jobs:
        by_generator[row["generator"]].append(row)
    first = inflight[0] if inflight else None
    plan = RUN / "runtime/generator_order.json"
    if plan.exists():
        order = json.loads(plan.read_text())
        require(len(order) == len(GENERATORS) and set(order) == set(GENERATORS), "Invalid generator order")
    else:
        order = list(GENERATORS)
        if first is not None:
            order.remove(first["generator"])
            order.insert(0, first["generator"])
        temporary = plan.with_suffix(".tmp")
        temporary.write_text(json.dumps(order, indent=2) + "\n")
        temporary.replace(plan)
    print(f"{now()} grouped dispatch: {' → '.join(order)}; checkpointed={len(done)}", flush=True)
    for generator in order:
        rows = by_generator[generator]
        pending = [row for row in rows if row["job_id"] not in done]
        print(f"{now()} {generator}: {len(pending)} pending of {len(rows)}", flush=True)
        if first is not None and generator == first["generator"]:
            yield first
        for row in rows:
            if row is not first:
                yield row


def main():
    with (RUN/"runtime/generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs=read_csv(RUN/"manifests/generation_jobs_full.csv")
        require(len(jobs)==6416 and Counter(r["generator"] for r in jobs)==dict.fromkeys(GENERATORS,1604),
                "Wrong frozen task manifest")
        configs={g:json.loads((RC/"configs/generators"/f"{g}.json").read_text()) for g in GENERATORS}
        templates={g:json.loads(Path(c["workflow"]).read_text()) for g,c in configs.items()}
        verify_service(templates)
        for row in jobs:
            assert (row['role']=='audit' and row['level'] in ('L1','L2','L3','L4') and row['seed'] in ('2027','2028')) or row['role']=='replay' 
        done=load_metadata()
        assert set(done).issubset({r["job_id"] for r in jobs})
        for row in jobs:
            if row["job_id"] in done:
                assert all(done[row["job_id"]][k]==v for k,v in row.items())
        failures=[]
        ERRORS.touch(exist_ok=True)
        for row in scheduled_jobs(jobs, done):
            job_id=row["job_id"]
            if job_id in done:
                previous=done[job_id]
                require(sha(Path(row["output_path"]))==previous["output_sha256"],f"Corrupt committed output {job_id}")
                continue
            for attempt in range(1,4):
                try:
                    result=run_job(row,configs[row["generator"]],templates[row["generator"]])
                    break
                except (TimeoutError, ConnectionError, urllib.error.URLError) as error:
                    if isinstance(error,urllib.error.HTTPError) and error.code<500:
                        append(ERRORS,dict(job_id=job_id,attempt=attempt,timestamp=now(),error=error.read().decode(errors="replace")))
                        raise
                    append(ERRORS,dict(job_id=job_id,attempt=attempt,timestamp=now(),error=str(error)))
                    if attempt==3:
                        raise
                    time.sleep(3*attempt)
                except Exception as error:
                    append(ERRORS,dict(job_id=job_id,attempt=attempt,timestamp=now(),error=str(error)))
                    failures.append({**row,"status":"failed","error":str(error)})
                    write_csv(RUN/"manifests/failed_jobs.csv",failures)
                    raise
            append(METADATA,result)
            done[job_id]=result
            print(f"{now()} {len(done)}/{len(jobs)} {job_id} {result['runtime']:.3f}s",flush=True)
        with (RUN/"manifests/failed_jobs.csv").open("w") as stream:
            stream.write("job_id,status,error\n")
        write_csv(RUN/"metadata/generation_runtime.csv",[
            {k:r[k] for k in ("job_id","generator","prompt_id","runtime","generation_timestamp")} for r in done.values()])
        print(f"Committed {len(done)}/{len(jobs)} physical outputs",flush=True)


if __name__=="__main__":
    main()
