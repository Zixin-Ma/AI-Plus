"""Exercise SDK train + streaming predict in the exported filesystem with unprivileged processes."""
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / "校赛/work"
OUT = ROOT.parent / "work/v13"

sys.path.insert(0, str(WORK / "sdk"))
from tests.support import Host


def check(root, key):
    data, previous, model = [root / n for n in ("data", "previous", "model")]
    for d in (data, previous, model):
        d.mkdir(exist_ok=True)
    def launch(action):
        return [shutil.which("chroot"), "--userspec=65534:65534", str(root), "/usr/local/bin/python3",
                "-B", "/app/harness.py", action]
    sample = next(iter((WORK/key/"public/validation.jsonl").open()))
    task = "classification" if key == "A" else "regression"
    for name in ("train.jsonl", "validation.jsonl"):
        shutil.copyfile(WORK/key/"public"/name, data/name)
    history = []
    for i in [1, 2, 3]:
        for f in previous.iterdir():
            f.unlink()
        parent = WORK/key if i == 1 else model
        names = ["checkpoint.npz"] + [aux for aux in ("head.npz","reference.npz") if (parent/aux).is_file()]
        entries = []
        for name in names:
            shutil.copyfile(parent/name, previous/name)
            entries.append({"path":name,"sha256":hashlib.sha256((previous/name).read_bytes()).hexdigest()})
        frame = dict(resource_limits={"artifact_upload_protocol":"chunked-v1"}, protocol="contest.harness.workspace.v2", prompt="Public SDK integration test.",
                     prompt_version="replay", dataset_key=key, round_index=i, task_contract={"task":task},
                     model_name="Qwen/Qwen3.8-27B", max_output_tokens=160, artifacts=[],
                     parent_checkpoint_sha256="sha256:"+entries[0]["sha256"], parent_artifact={
                     "artifact_id":"parent","artifact":{"checkpoint_paths":names,"code_paths":[]}, "files":entries})
        env = {"PATH":"/usr/local/bin:/usr/bin:/bin", "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"}
        proc = subprocess.Popen(launch("train"), stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,text=True,env=env)
        call_ids = []
        def answer(messages, options):
            ordinal = len(call_ids)
            call_id = f"replay-{key}-{i}-{ordinal + 1}"
            call_ids.append(call_id)
            review = any("Choose one of" in message["content"] for message in messages)
            response = "candidate|public gain" if review else "refit|half|refresh the condition expert"
            if review and i == 3:
                response = "parent|hold current deployment"
            return {"request_id": call_id, "choices": [{"message": {"content": response}}]}

        agent = Host(frame, answer, history=history)
        thread = agent.serve(proc)
        code = proc.wait(timeout=180)
        thread.join(5)
        if code or agent.failure or not agent.record:
            raise RuntimeError((agent.failure, proc.stderr.read()))
        assert len(call_ids) in (1, 2)
        assert agent.record["model_call_ids"] == call_ids
        assert agent.record["history_ids"] == [r["id"] for r in history]
        config = agent.record["configuration"]
        assert config["steps"] > config["old_steps"]
        assert len(call_ids) == 1 + int(config["replanned"])
        assert len(config["static_groups"]) > 1
        assert config["deployed"] in ("parent","candidate")
        if i == 3:
            assert config["deployed"] == "parent"
        history.append({"id": f"round-{key}-{i}", **agent.record})
        candidate, = (root/"workspace").glob("candidate-*")
        for f in model.iterdir():
            f.unlink()
        chosen = candidate if config["deployed"] == "candidate" else previous
        assert agent.record["selected_artifact_id"] == ("model-test-1" if chosen == candidate else "parent")
        for p in chosen.iterdir():
            shutil.copyfile(p, model/p.name)
        shutil.rmtree(candidate)
        child = subprocess.Popen(launch("predict"),stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
        line = json.dumps({"task":task,"inputs":json.loads(sample)["inputs"]})
        for _ in range(2):
            child.stdin.write(line+"\n")
            child.stdin.flush()
            assert select.select([child.stdout],[],[],10)[0], "missing streamed response"
            value = json.loads(child.stdout.readline())["outputs"]
            assert (isinstance(value,list) and len(value)==6) if key=="A" else (value["value"]>=0)
        child.stdin.close()
        assert child.wait(timeout=5)==0
        print(f"{key} round {i}: SDK train, parent digest, candidate upload, "
              f"{len(call_ids)} model receipt(s), acknowledgement and streaming predict OK", flush=True)
    if key in ("B","C"):
        target=root/"parity"/key
        target.parent.mkdir(exist_ok=True)
        shutil.copytree(model,target)



PARITY_PROGRAM = '\nimport hashlib\nimport importlib\nimport json\nfrom pathlib import Path\nimport sys\nfrom types import ModuleType\n\nsys.path.insert(0,"/app")\nimport numpy as np\nimport contest_submission as agent\nfrom serving import prepare\n\npayload=json.load(sys.stdin)\nassert np.__version__=="2.2.6",np.__version__\nkey=payload["key"]\nname={"B":"bearing","C":"engine"}[key]\ncurrent=importlib.import_module(name)\nassert hashlib.sha256(Path(current.__file__).read_bytes()).hexdigest()==payload["current_sha256"]\nassert hashlib.sha256(Path(agent.__file__).read_bytes()).hexdigest()==payload["wrapper_sha256"]\nassert hashlib.sha256(payload["old_source"].encode()).hexdigest()==payload["old_sha256"]\nlegacy=ModuleType("immutable_v12_"+name)\nlegacy.__file__="<immutable V12/"+name+".py>"\nexec(compile(payload["old_source"],legacy.__file__,"exec"),legacy.__dict__)\nmodel,head,read=agent.artifact(Path("/parity")/key)\nassert head and "backbone_only" not in head,"SDK must produce a learned regression head"\nx=np.asarray([read(row)for row in payload["inputs"]],dtype=float)\nassert len(x)==512 and x.shape[1]==len(model.mean)\nif key=="B":\n    # Scale vibration magnitude while preserving valid frequencies and shape ratios.\n    # A waveform amplitude multiplier scales magnitudes linearly and band energy quadratically.\n    blocks=[]\n    linear={"rms","peak","peak_to_peak","mean_abs","spectral_rms"}\n    for factor in (1.e4,1.e-4):\n        block=x[:16].copy()\n        for column,path in enumerate(model.meta["paths"]):\n            feature=json.loads(path)[-1][1]\n            if feature in linear:\n                block[:,column]*=factor\n            elif feature.startswith("band")and"energy"in feature:\n                block[:,column]*=factor*factor\n        blocks.append(block)\n    extreme=np.vstack(blocks)\n    extreme_name="physical_amplitude_extreme32"\nelse:\n    extreme=np.vstack((x[:16]*1.e4,-x[:16]*1.e4,np.zeros_like(x[:16])))\n    extreme_name="finite_stress48"\ngroups={"public512":x,extreme_name:extreme,"single_public":x[:1],"single_extreme":extreme[:1]}\nif key=="B"and"energy_columns"in head:\n    boundary=x[:8].copy()\n    bounds=np.asarray(head["energy_bounds"])\n    for side,column in enumerate(np.asarray(head["energy_columns"]).ravel()):\n        boundary[::2,int(column)]=bounds[0,side]\n        boundary[1::2,int(column)]=bounds[1,side]\n    groups["energy_boundary8"]=boundary\nfamilies={"sdk_selected":head}\nif key=="C":\n    with np.load(Path("/parity")/key/"reference.npz",allow_pickle=False)as archive:\n        anchors={"anchor_"+param:archive[param].copy()for param in("w1","b1","w2","b2")}\n    plain={field:value for field,value in head.items()if not field.startswith("anchor_")}\n    families.update({"anchor025":dict(plain,**anchors,anchor_mix=np.asarray(.25)),\n                     "anchor065":dict(plain,**anchors,anchor_mix=np.asarray(.65))})\nresults=[]\nfor group,rows in groups.items():\n    cache=current.CandidatePredictionCache(model)if key=="C"else None\n    for family,fitted in families.items():\n        expected=legacy.predict(model,fitted,rows)\n        actual=current.predict(model,fitted,rows)\n        assert np.isfinite(expected).all()and np.isfinite(actual).all()\n        assert np.array_equal(expected,actual),(key,group,family,"legacy/current raw")\n        if cache is not None:\n            cached=cache.predict(fitted,rows)\n            assert np.array_equal(expected,cached),(key,group,family,"candidate cache")\n            assert np.array_equal(cached,cache.predict(fitted,rows)),"repeated cache read"\n        # Exercise identical outer wrapping over the old/new expert predictions.\n        sys.modules[name]=legacy\n        try:\n            old_wrapped=agent.values(key,model,fitted,rows)\n            old_single=prepare(key,model,fitted)\n        finally:\n            sys.modules[name]=current\n        wrapped=agent.values(key,model,fitted,rows)\n        assert np.array_equal(old_wrapped,wrapped),(key,group,family,"outer wrapper")\n        if cache is not None:\n            cached_wrapped=agent.values(key,model,fitted,rows,engine_cache=cache)\n            assert np.array_equal(old_wrapped,cached_wrapped),(key,group,family,"wrapped cache")\n        new_single=prepare(key,model,fitted)\n        sample=rows[:min(16,len(rows))]\n        before=np.asarray([old_single(row)["value"]for row in sample])\n        after=np.asarray([new_single(row)["value"]for row in sample])\n        assert np.array_equal(before,after),(key,group,family,"streaming scalar")\n        results.append(dict(group=group,family=family,rows=len(rows),scalar_rows=len(sample),\n            raw_array_equal=True,outer_array_equal=True,stream_array_equal=True,\n            cache_array_equal=True if cache is not None else None))\n    if cache is not None:\n        assert cache.core_calls==1,(group,"core should be shared across anchor families",cache.core_calls)\n        results[-1]["cache_core_calls"]=cache.core_calls\n        results[-1]["cache_anchor_calls"]=cache.anchor_calls\ninvalid_results=[]\nif key=="B":\n    def outcome(function):\n        try:\n            result=function()\n        except Exception as error:\n            return ("rejected",type(error).__name__,str(error))\n        result=np.asarray(result,dtype=float)\n        assert np.isfinite(result).all(),"Nonfinite outputs escaped a prediction contract"\n        return ("accepted",result)\n    invalid=[]\n    bad=x[:4].copy()\n    bad[:,np.asarray(head["order_cols"],dtype=int)]=-1.e6\n    invalid.append(("invalid_negative_frequency",bad))\n    bad=x[:1].copy()\n    bad[:,0]=np.nan\n    invalid.append(("nonfinite_features",bad))\n    for group,rows in invalid:\n        def raw_outcome(module):\n            try:\n                return ("returned",np.asarray(module.predict(model,head,rows)))\n            except Exception as error:\n                return ("rejected",type(error).__name__,str(error))\n        with np.errstate(over="ignore",invalid="ignore",divide="ignore"):\n            raw_old=raw_outcome(legacy)\n            raw_new=raw_outcome(current)\n            assert raw_old[0]==raw_new[0],(group,"Raw input handling differs")\n            if raw_old[0]=="rejected":\n                assert raw_old==raw_new and raw_old[1]=="ValueError",(group,"Raw validation error differs")\n                raw_nonfinite=False\n                raw_rejection=raw_old[1]+":"+raw_old[2]\n            else:\n                assert np.array_equal(raw_old[1],raw_new[1],equal_nan=True),(group,"legacy/current raw invalid")\n                assert not np.isfinite(raw_old[1]).all(),(group,"Expected the malformed probe to expose rejection")\n                raw_nonfinite=True\n                raw_rejection=None\n            sys.modules[name]=legacy\n            try:\n                old_batch=outcome(lambda:agent.values(key,model,head,rows))\n                old_stream=prepare(key,model,head)\n                old_scalar=outcome(lambda:[old_stream(row)["value"]for row in rows])\n            finally:\n                sys.modules[name]=current\n            new_batch=outcome(lambda:agent.values(key,model,head,rows))\n            new_stream=prepare(key,model,head)\n            new_scalar=outcome(lambda:[new_stream(row)["value"]for row in rows])\n        assert old_batch[0]==new_batch[0]=="rejected",(group,"Batch must reject malformed nonfinite output")\n        assert old_batch==new_batch and old_batch[1]=="ValueError",(group,"Real batch prediction rejection must match")\n        if old_scalar[0]=="accepted":\n            assert new_scalar[0]=="accepted"and np.array_equal(old_scalar[1],new_scalar[1]),(group,"Streaming legacy/current behavior")\n            stream_status="both_finite_equal_existing_legacy_behavior"\n        else:\n            assert old_scalar==new_scalar,(group,"Streaming rejection differs")\n            stream_status="both_reject:"+old_scalar[1]+":"+old_scalar[2]\n        if group=="nonfinite_features":\n            assert old_scalar[0]=="rejected","Nonfinite feature rows must be rejected"\n        invalid_results.append(dict(group=group,rows=len(rows),\n            raw_equal_nan=True if raw_nonfinite else None,raw_nonfinite=raw_nonfinite,\n            raw_validation_error=raw_rejection,\n            batch_contract="both_reject:"+old_batch[1]+":"+old_batch[2],\n            streaming_contract=stream_status,\n            classification="Malformed inputs are separate from finite physical parity groups"))\nprint(json.dumps(dict(key=key,numpy_version=np.__version__,passed=True,groups=results,\n    invalid_inputs=invalid_results,\n    source_sha256=dict(old=payload["old_sha256"],current=payload["current_sha256"],\n                       outer_wrapper=payload["wrapper_sha256"]),\n    public_validation_sha256=payload["validation_sha256"],\n    conclusion="Valid physical probes require finite np.array_equal. Malformed probes never count as finite parity; their shared rejection or finite streaming behavior is explicitly recorded.",\n    no_auxiliary_script_files=True)))\n'

def deployment_parity(root):
    """Use real SDK-trained artifacts and the exported NumPy, without temporary scripts."""
    results={}
    env={"PATH":"/usr/local/bin:/usr/bin:/bin","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
    for key in ("B","C"):
        validation=WORK/key/"public/validation.jsonl"
        with validation.open()as rows:
            count=sum(1 for _ in rows)
        if count<512:
            raise ValueError("Need512 public validation rows for deployment parity")
        indices={i*(count-1)//511 for i in range(512)}
        with validation.open()as rows:
            inputs=[json.loads(line)["inputs"]for i,line in enumerate(rows)if i in indices]
        module={"B":"bearing.py","C":"engine.py"}[key]
        old_source=(ROOT.parent/"V12"/module).read_text()
        payload=dict(key=key,inputs=inputs,old_source=old_source,
            old_sha256=hashlib.sha256(old_source.encode()).hexdigest(),
            current_sha256=hashlib.sha256((ROOT/module).read_bytes()).hexdigest(),
            wrapper_sha256=hashlib.sha256((ROOT/"contest_submission.py").read_bytes()).hexdigest(),
            validation_sha256=hashlib.sha256(validation.read_bytes()).hexdigest())
        reply=subprocess.run([shutil.which("chroot"),"--userspec=65534:65534",str(root),
            "/usr/local/bin/python3","-B","-c",PARITY_PROGRAM],
            input=json.dumps(payload),capture_output=True,text=True,env=env,timeout=180)
        if reply.returncode:
            raise RuntimeError(f"{key} exported-NumPy parity failed: "+reply.stderr)
        result=json.loads(reply.stdout)
        assert result["passed"]and result["numpy_version"]=="2.2.6"
        results[key]=result
        print(f"{key}: deployment NumPy2.2.6 old/new/cache parity "
              f"{len(result['groups'])} groups np.array_equal PASS",flush=True)
    import numpy
    proof=dict(passed=True,host_numpy_version=numpy.__version__,deployment_numpy_version="2.2.6",
        source="Actual SDK three-round selected B/C artifacts inside the exported filesystem",
        comparisons=results,temporary_files="Only SDK artifacts and export inside the auto-clean TemporaryDirectory; legacy source passed over JSON stdin and executed in ModuleType.",
        platform_evaluations_used=0)
    (OUT/"deployment-parity.json").write_text(json.dumps(proof,indent=2))
    print("Deployment parity: all B/C old/new/cache and scalar groups PASS",flush=True)
    return proof


def main():
    proof=OUT/"deployment-parity.json"
    if proof.exists():
        proof.unlink()
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        root=Path(tmp)
        archive=OUT/"delivery/harness.tar"
        with archive.open("rb") as file:
            export=subprocess.Popen([str(WORK/"tools/crane"),"export","-","-"],stdin=file,stdout=subprocess.PIPE)
            extract=subprocess.run(["tar","-xf","-","-C",tmp],stdin=export.stdout)
            export.stdout.close()
            if extract.returncode or export.wait():
                raise RuntimeError("could not extract the image")
        root.chmod(0o755)
        (root/"workspace").mkdir(exist_ok=True)
        os.chown(root/"workspace",65534,65534)
        result=subprocess.check_output([shutil.which("chroot"),"--userspec=65534:65534",tmp,"/usr/local/bin/python3",
                                        "-B","/app/harness.py","describe"],text=True)
        print(result,flush=True)
        assert json.loads(result)["sdk_version"]=="1.0.4"
        for key in "ABC":
            (root/"model").mkdir(exist_ok=True)
            for p in (root/"model").iterdir():
                p.unlink()
            check(root,key)
        deployment_parity(root)


if __name__=="__main__":
    main()
