# QLever Wikidata Endpoint Setup

Primary evaluation target. Live WDQS (`SPARQL_EXECUTOR=wdqs`) is only for smoke tests — rate limits break large voting evals.

## Why QLever

Reproducible answer sets (same dump for gold and predicted SPARQL), no public WDQS rate limits, fast enough for thousands of eval queries.

## Storage

Shared `bird-model-storage` PVC (~400 GiB at `/data`). Budget is tight: index + 27B models + HF cache must coexist. Prefer the **truthy** dump and sequence carefully — see [`PHASE1_RUN.md`](PHASE1_RUN.md#storage-sequencing-order-matters). Recommended path: `/data/qlever`.

| Dataset | Compressed dump | QLever index |
|---------|-----------------|--------------|
| Wikidata **full** (`latest-all`) | ~153 GB | ~500 GB (does not fit) |
| Wikidata **truthy** (`latest-truthy`) | ~71 GB | ~185–200 GB (fits, tight) |

On a truthy-only index some gold queries return empty; `validate_vllm.py` excludes those so they cannot inflate accuracy.

## QLever endpoint (sidecar)

`scripts/serve_qlever.sh` needs Docker and will not run inside the OpenShift pod. Do not copy QLever binaries into the training image either (ABI mismatch: QLever image is Ubuntu 24.04, training base is 22.04).

Run QLever as a **second container in the same pod** instead. Containers share the network namespace (`http://localhost:7019`) and the same RWO PVC.

### 1. Sidecar

Already defined in `openshift/deployment.yaml`. Apply that manifest (scale `deploy/nl2sql` to 0 first — shared RWO PVC).

To re-add under `spec.template.spec.containers`:

```yaml
        - name: qlever
          image: docker.io/adfreiburg/qlever:latest
          command: ["sleep", "infinity"]   # serve manually; avoids rebuild-on-restart
          env:
            - name: PATH
              value: /qlever:/qlever/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
          volumeMounts:
            - name: isilon-storage
              mountPath: /data
```

Mount the PVC at `/data`, not `/qlever` (that would hide the binaries).

### 2. Build the truthy index (before downloading/training the LLM)

Stage the Qleverfile from the training container:

```bash
oc rsh deploy/kgqa
mkdir -p /data/qlever && cp /app/scripts/Qleverfile.wikidata-truthy /data/qlever/Qleverfile
exit
```

Then build/serve from the sidecar:

```bash
oc rsh -c qlever deploy/kgqa
cd /data/qlever
qlever get-data           # ~71 GB download
qlever index              # several hours; watch: df -h /data
rm -f latest-truthy.nt.gz # delete dump as soon as indexing succeeds
qlever start              # port 7019
```

`qlever index` is the tightest moment on the PVC (external sort scratch + growing index). On pod restart, just `qlever start` again.

### 3. Point the pipeline at it

```bash
export SPARQL_EXECUTOR=qlever
export QLEVER_ENDPOINT=http://localhost:7019
python run_project.py 20   # smoke test
```

## Drift neutralization

LC-QuAD gold SPARQL targets ~2018 Wikidata. Do not compare against frozen 2018 answer keys. Execute gold and predicted SPARQL on the **same** endpoint, then compare answer sets (`wikidata_executor.answers_equal`). Implemented in `validate_vllm.py`.

## Fallback: live WDQS

```bash
export SPARQL_EXECUTOR=wdqs
python run_project.py 20
```

Use sparingly.
