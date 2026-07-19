# QLever Wikidata Endpoint Setup

Primary evaluation target for FinetuneKGQA. Live WDQS (`SPARQL_EXECUTOR=wdqs`) is only for smoke tests.

## Why QLever

- Reproducible answer sets (same dump for gold and predicted SPARQL)
- No public WDQS rate limits during voting/retries
- Fast enough for thousands of eval queries

## Storage

- Expect **~100–200 GiB** for a usable Wikidata index (plus dump download space during build)
- This project shares the existing **`bird-model-storage`** PVC (~400 GiB total),
  mounted at `/data` by the `kgqa` deployment. Budget is **tight**: index +
  27B base/merged models + HF cache must all coexist. Prefer the **truthy**
  dump (`latest-truthy`) and sequence the build to stay under budget:
  download dump -> build index -> delete dump; train -> merge -> delete base cache.
- Recommended path on the pod: `/data/qlever`
- **Eval note:** on a truthy-only (or otherwise incomplete) index, some gold
  queries return empty. `validate_vllm.py` excludes items whose gold errors or
  returns empty on the endpoint, so those cannot be falsely counted as matches.

## Reference sizes (2025/2026 dumps)

| Dataset | Compressed dump | QLever index on disk |
|---------|-----------------|----------------------|
| Wikidata **full** (`latest-all`) | ~153 GB | **~500 GB** (does NOT fit the 400 GB PVC) |
| Wikidata **truthy** (`latest-truthy`) | ~71 GB | **~185–200 GB** (fits, tight) |

Full Wikidata is not viable on the shared 400 GB PVC. **Use truthy.**

## QLever endpoint (sidecar)

`scripts/serve_qlever.sh` uses Docker and will **not** run inside the OpenShift
pod (no docker/DinD). Do **not** try to copy the QLever binaries into the
training image either: the official QLever image is Ubuntu 24.04 (glibc 2.39,
`libicu74`, `boost1.83`, ...) and its binaries are not ABI-compatible with the
Ubuntu 22.04 CUDA base used here.

Instead, run the official QLever image as a **second container in the same pod**.
Containers in a pod share the network namespace, so the training container still
reaches it at `http://localhost:7019`, and both containers mount the same
ReadWriteOnce PVC (no cross-node RWO conflict, because it's one pod).

### 1. Sidecar on the `kgqa` deployment

The QLever sidecar is already defined in `openshift/deployment.yaml`. Apply that
manifest (scale `deploy/nl2sql` to 0 first — shared RWO PVC), then continue.

If you ever need to re-add it under `spec.template.spec.containers`:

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

The PVC is already declared as the `isilon-storage` volume; do **not** mount it
at `/qlever` (that would hide the binaries). `oc apply` and let it roll out.
### 2. Build the truthy index (do this BEFORE downloading/training the LLM)

The sidecar only mounts `/data`, so first stage the Qleverfile onto the shared
PVC from the training container (which has both `/app` and `/data`):

```bash
oc rsh deploy/kgqa                   # training container (has /app)
mkdir -p /data/qlever && cp /app/scripts/Qleverfile.wikidata-truthy /data/qlever/Qleverfile
exit
```

Then build/serve from the QLever sidecar:

```bash
oc rsh -c qlever deploy/kgqa         # qlever sidecar
cd /data/qlever
qlever get-data           # ~71 GB download
qlever index              # several hours; watch disk with:  watch df -h /data
rm -f latest-truthy.nt.gz # delete the dump the moment indexing succeeds
qlever start              # serves on port 7019 (see Qleverfile)
```

Keep an eye on `df -h /data` during `qlever index` — the external sort writes
scratch on top of the growing index, so this is the tightest moment on the PVC.
On pod restart, just `qlever start` again (no rebuild).

### 3. Point the pipeline at it (from the training container)

```bash
export SPARQL_EXECUTOR=qlever
export QLEVER_ENDPOINT=http://localhost:7019
python run_project.py 20   # smoke test
```

## Drift neutralization

LC-QuAD 2.0 gold SPARQL was written against ~2018 Wikidata. Do **not** compare against frozen 2018 answer keys. Instead:

1. Execute the **gold** SPARQL on your endpoint → gold answer set  
2. Execute the **predicted** SPARQL on the same endpoint → predicted answer set  
3. Compare with set-equality (`src/utils/wikidata_executor.answers_equal`)

This is implemented in `src/validate/validate_vllm.py`.

## Fallback: live WDQS

```bash
export SPARQL_EXECUTOR=wdqs
python run_project.py 20
```

Use sparingly — rate limits will break large voting evals.

## Blazegraph alternative

Blazegraph is supported by some older KGQA stacks but is heavier and less maintained. Prefer QLever unless you already have a Blazegraph Wikidata instance. If you must use Blazegraph, set:

```bash
export SPARQL_EXECUTOR=qlever   # reuse POST form client
export QLEVER_ENDPOINT=http://localhost:9999/bigdata/sparql
```

and verify with option `20`.
