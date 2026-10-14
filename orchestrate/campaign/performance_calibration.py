"""Pre-reservation proof of one complete committed A/A draw for the exact source."""
from __future__ import annotations
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from enginetailor.models.minicpm import performance_contract as pins
from enginetailor.models.minicpm import bench_performance_pair as bench
from enginetailor.models.minicpm.contract import sha256_file
from .source_gain_review import regular_file


def selection(argv):
    values=[arg.split("=",1)[1] for arg in argv if arg.startswith("--selection=")]
    if len(values)!=1 or values[0] not in {"off","on"}:
        raise ValueError("calibration needs one compiled source selection")
    return values[0]


def git(repo,*args):
    return subprocess.check_output(["git","-C",str(repo),*args])


def runtime_at(repo,commit):
    if not re.fullmatch(r"[0-9a-f]{40}",commit):
        raise ValueError("calibration base must be an exact commit")
    paths=git(repo,"ls-tree","-r","--name-only",commit,"--","enginetailor/models/minicpm").decode().splitlines()
    files={p:hashlib.sha256(git(repo,"show",commit+":"+p)).hexdigest() for p in paths
           if Path(p).parent.as_posix()=="enginetailor/models/minicpm" and p.endswith(".py")}
    if not files:
        raise ValueError("calibration base has no MiniCPM runtime source")
    return files


def timestamp(data,prefix):
    value=data[prefix+"_unix_ns"]
    if type(value) is not int or value<=0:
        raise ValueError("calibration collector needs positive integer whole-draw timestamps")
    parsed=datetime.fromisoformat(data[prefix+"_utc"].replace("Z","+00:00"))
    if parsed.tzinfo is None or abs(parsed.timestamp()-value/1e9)>1e-6:
        raise ValueError("calibration collector UTC/ns timestamp binding mismatch")
    return value


def validate(repo,binding,base,mode,*,as_of_unix_ns=None,main_commit=None):
    pins.require_frozen()
    if not isinstance(binding,dict) or set(binding)!={"path","sha256"}:
        raise ValueError("source dispatch needs compiled calibration path/hash")
    relative=binding["path"]
    if not relative.startswith(f"campaigns/{pins.CAMPAIGN}/calibration/"):
        raise ValueError("calibration must live in its own committed campaign evidence")
    path=regular_file(repo,relative)
    if not re.fullmatch(r"[0-9a-f]{64}",binding["sha256"]) or sha256_file(path)!=binding["sha256"]:
        raise ValueError("calibration receipt hash mismatch")
    # A local file, worker artifact or invented result boolean supplies no
    # manager authority. Capture the immutable main commit containing bytes.
    committed=git(repo,"show","refs/heads/main:"+relative)
    if committed!=path.read_bytes():
        raise ValueError("calibration receipt must match committed main before reservation")
    recorded_commit=main_commit or git(repo,"log","-1","--format=%H","refs/heads/main","--",relative).decode().strip()
    if (not re.fullmatch(r"[0-9a-f]{40}",recorded_commit)
            or git(repo,"show",recorded_commit+":"+relative)!=committed):
        raise ValueError("calibration main commit binding differs")
    subprocess.run(["git","-C",str(repo),"merge-base","--is-ancestor",recorded_commit,"refs/heads/main"],check=True,capture_output=True)
    data=json.loads(committed)
    expected={"status":"completed","mode":"aa","selection":mode,"protocol_id":pins.PROTOCOL_ID,
              "base_commit":base,"candidate_commit":base,"benchmark_sha256":sha256_file(bench.__file__),
              "producer_bindings":bench.producers(),"original_sha256":pins.ORIGINAL_SHA256,
              "tpot_scope":bench.TPOT_SCOPE,
              "reference_sha256":pins.REFERENCE_SHA256,"original_worker_sha256":pins.ORIGINAL_WORKER_SHA256,
              "dspark_default_on":False,"default_on_admission":False,"source_default_active":mode=="off"}
    if any(data.get(k)!=v for k,v in expected.items()):
        raise ValueError("calibration source/selection/producer/corpus/mode binding mismatch")
    started,finished=timestamp(data,"started"),timestamp(data,"finished")
    validated=time.time_ns() if as_of_unix_ns is None else as_of_unix_ns
    if type(validated) is not int or not started<finished<=validated or finished-started>3600*10**9:
        raise ValueError("complete calibration must finish within3600s before dispatch validation")
    bindings=runtime_at(repo,base)
    if data["base_runtime_bindings"]!=bindings or data["candidate_runtime_bindings"]!=bindings:
        raise ValueError("calibration must measure exact immutable dispatch-base runtime bytes")
    cases=json.loads(pins.REFERENCE_PATH.read_bytes())["cases"]
    oracle=json.loads(pins.REFERENCE_PATH.read_bytes())
    inputs=json.loads((pins.ORIGINAL_PATH/"inputs.json").read_bytes())
    from enginetailor.models.minicpm.contract import canonical_hash
    from enginetailor.models.minicpm.dspark_contract import draft_identity
    identity={"snapshot":oracle["snapshot"],"draft":draft_identity(data["identity"]["draft"]["path"]),
              "suite_sha256":pins.SUITE_SHA256,"inputs_sha256":canonical_hash(inputs)}
    # The oracle snapshot carries the same exact manifest/path as the source
    # arm snapshot; originals also pin this identity through require_frozen.
    result=bench.decide(data["arms"],base,base,cases,mode,mode="aa",expected_identity=identity,
                        expected_bindings={"base":bindings,"candidate":bindings})
    if result["calibration_passed"] is not True or data.get("calibration_passed") is not True:
        raise ValueError("complete prospective A/A interval/case/timing calibration is red")
    for key in ("statistical","timing_guards","identity","environment","environment_sha256","incremental_gain_passed"):
        if data.get(key)!=result[key]:
            raise ValueError("calibration summary differs from all forty raw arms")
    return {**binding,"main_commit":recorded_commit,"base_commit":base,"selection":mode,
            "identity":result["identity"],"environment":result["environment"],
            "environment_sha256":result["environment_sha256"],"base_runtime_bindings":bindings,
            "producer_bindings":data["producer_bindings"],"tpot_scope":bench.TPOT_SCOPE,
            "finished_unix_ns":finished,"validated_unix_ns":validated,
            "validated_utc":bench.utc_from_ns(validated)}


def confirm(repo,task,contract,mode):
    proof=task.get("performance_calibration")
    if not isinstance(proof,dict):
        raise ValueError("task lacks controller pre-reservation calibration proof")
    expected=contract["acceptance"].get("performance_calibration")
    if (not isinstance(expected,dict) or any(proof.get(k)!=v for k,v in expected.items())
            or proof.get("base_commit")!=task["base_commit"] or proof.get("selection")!=mode):
        raise ValueError("calibration proof differs from immutable compiled task/base/selection")
    validated,reserved=proof["validated_unix_ns"],proof["reservation_not_before_unix_ns"]
    dispatch=datetime.fromisoformat(task["dispatched_utc"].replace("Z","+00:00"))
    if (type(reserved) is not int or type(validated) is not int or dispatch.tzinfo is None
            or not validated<=reserved or not reserved/1e9<dispatch.timestamp()+1):
        raise ValueError("calibration proof must precede authoritative task reservation")
    actual=validate(repo,expected,task["base_commit"],mode,as_of_unix_ns=validated,main_commit=proof["main_commit"])
    if any(proof.get(k)!=v for k,v in actual.items()):
        raise ValueError("calibration proof changed since pre-reservation validation")
    return proof
