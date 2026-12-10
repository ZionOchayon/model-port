# Path to production on Amazon EKS

modelport runs on one kind node, and CI proves it there end to end. It has **not** been run on a cloud cluster. This page is a plan, not a feature: what already carries over to Amazon EKS, what has to change, in which order, and how each step would be proven. Nothing here is claimed to work until it has been run.

## What carries over unchanged

These parts don't depend on kind:

- **Kubernetes access.** Platform code uses the in-cluster config (`load_incluster_config`) and only falls back to a kubeconfig outside the cluster ([`kube.py`](../platform/src/modelport_platform/kube.py)).
- **The three Ray patterns.** KubeRay's `RayJob`, `RayCluster` and `RayService` are the same CRDs on any cluster: a RayJob per training run, the shared cluster for evaluation and batch ([ADR-0013](adr/0013-shared-cluster-for-eval-and-batch.md)), and one RayService for serving.
- **The lifecycle.** Airflow is the only writer of aliases ([ADR-0010](adr/0010-airflow-single-writer.md)), MLflow is the source of truth, and the Serve config is rendered from registry state ([ADR-0018](adr/0018-serve-state-from-registry.md)).
- **Monitoring.** The Prometheus rules, alerts and dashboards are plain kube-prometheus-stack objects.
- **The checks.** `make demo` and `make verify` talk to the cluster through the same services, so they can prove a cloud install the same way they prove a local one.

## Phase 1: run it as it is, on EKS

Goal: the same platform at the same scale, on one EKS managed node group (8 vCPU, 32 GiB), proven by `make demo` and `make verify`.

| Today (kind)                                                                                                                     | On EKS                                                    | Change                                                                              |
| -------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `scripts/images.sh` builds the images and loads them into the kind node; image names have no registry (`modelport/ray:<commit>`) | Push to Amazon ECR                                        | A registry prefix in the image references and the Helm values                       |
| `storageClassName: standard` (kind's local-path) for PostgreSQL, MinIO and Prometheus                                            | `gp3` through the EBS CSI driver                          | A kustomize overlay and a values override                                           |
| `scripts/up.sh` creates the kind cluster and sizes pods by profile (`smoke`, `full`)                                             | The cluster is created separately (`eksctl` or Terraform) | Split cluster creation from installation; `up.sh` installs into the current context |
| Kubernetes 1.37 (the kind node image in `versions.env`)                                                                          | The versions EKS offers                                   | Pin a version EKS supports, then rerun the version checks                           |
| `make ui` port-forwards every UI                                                                                                 | Same, for a first run                                     | None                                                                                |

S3 needs more than configuration. Today every S3 client gets an explicit endpoint and access keys from the environment ([`s3.py`](../platform/src/modelport_platform/s3.py), [`settings.py`](../platform/src/modelport_platform/settings.py)). With MinIO kept in the cluster for this phase, nothing changes. Moving to Amazon S3 with IRSA or EKS Pod Identity needs the endpoint and keys to become optional, so boto3 and pyarrow fall back to their default credential chain. That is a small change, and it needs its own unit test.

**Proof:** `make demo` and `make verify` pass on EKS, and the elapsed time and node size are recorded.

## Phase 2: managed state

Goal: no stateful service runs as a single pod with a single volume.

| Today                                                                                                              | Replace with                                 | Why                                                                           |
| ------------------------------------------------------------------------------------------------------------------ | -------------------------------------------- | ----------------------------------------------------------------------------- |
| PostgreSQL, one replica on one PVC (plain manifest, [ADR-0004](adr/0004-plain-manifests-for-stateful-services.md)) | Amazon RDS for PostgreSQL, Multi-AZ          | Backups, failover and upgrades for the metadata of both MLflow and Airflow    |
| MinIO, one replica on one PVC, built from an archived repository ([ADR-0003](adr/0003-minio-built-from-source.md)) | Amazon S3 with IRSA (Phase 1 code change)    | Durable datasets, checkpoints, artifacts and inference logs; no static keys   |
| Secrets generated once by `scripts/secrets.sh` into Kubernetes Secrets                                             | AWS Secrets Manager through External Secrets | Rotation and an audit trail                                                   |
| MLflow, one replica                                                                                                | Two or more replicas behind its Service      | MLflow keeps no state of its own once the database and the store are external |

This phase supersedes ADR-0003 and ADR-0004; each replacement gets a new ADR.

## Phase 3: scale the compute

Goal: work grows with nodes, not with the size of one pod.

| Limit today                                                                                                                           | Where                                                                                                                                              | Change                                                                                                                |
| ------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Airflow runs every task inside the scheduler pod (`LocalExecutor`, parallelism 8)                                                     | [ADR-0005](adr/0005-airflow-3-localexecutor.md), `deploy/helm/airflow.values.yaml`                                                                 | `KubernetesExecutor`: a pod per task, sized per task                                                                  |
| Evaluation and batch for every model share at most 2 workers                                                                          | `maxReplicas: 2` in [`shared-raycluster.yaml`](../deploy/manifests/base/shared-raycluster.yaml)                                                    | A higher ceiling; the Ray autoscaler already scales the group from zero                                               |
| Nodes are fixed                                                                                                                       | The node group                                                                                                                                     | Karpenter node pools: CPU for platform and Serve, spot for training and batch, a GPU pool for models that ask for one |
| Each model's Serve replicas are a fixed number from `model.yaml`; the Serve worker group has fixed size (`minReplicas = maxReplicas`) | [`serve/config.py`](../platform/src/modelport_platform/serve/config.py), [`ray/manifests.py`](../platform/src/modelport_platform/ray/manifests.py) | Serve's `autoscaling_config` per deployment from `model.yaml`, and an autoscaling Serve worker group                  |
| One router replica per model                                                                                                          | [`serve/router.py`](../platform/src/modelport_platform/serve/router.py)                                                                            | Router replicas scale with the model                                                                                  |
| `drift_check` loads a day of inference logs into pandas inside the Airflow task                                                       | [`drift/check.py`](../platform/src/modelport_platform/drift/check.py)                                                                              | Compute PSI as a Ray Data job on the shared cluster; only the result returns to Airflow                               |
| Each Serve replica writes a small parquet file every 500 rows or 60 s                                                                 | [`serve/inference_log.py`](../platform/src/modelport_platform/serve/inference_log.py)                                                              | A daily compaction step, so drift reads a few large files                                                             |
| Training is CPU only (`use_gpu=False`)                                                                                                | [`train/strategies.py`](../platform/src/modelport_platform/train/strategies.py)                                                                    | A GPU field in `model.yaml` resources, passed to `ScalingConfig`                                                      |

**Proof:** `make bench` reruns on EKS. The results table gains rows for the larger shared cluster and for Serve under a load ramp. A drill shows Serve replicas scaling up under load and back down.

## Phase 4: more than one team

Goal: several teams share the platform without sharing a failure.

- **Access.** An ALB Ingress with SSO in front of Airflow, MLflow, Grafana and the Ray dashboard. Airflow's simple auth manager ([ADR-0005](adr/0005-airflow-3-localexecutor.md)) and MLflow without authentication are for development only.
- **Isolation.** One RayService per team or model group instead of one for every model, so a bad deploy cannot touch another team's models. Also a namespace with a ResourceQuota per team.
- **Ownership.** Model names scoped by team in the registry, and Airflow pools per team.

## Order and cost of proof

Each phase is proven before the next one starts. Phase 1 changes the least code and gives the first real evidence. Phase 2 removes the data-loss risks. Phase 3 is where scale is actually earned, and only `make bench` numbers count for it. Phase 4 matters only once a second team exists.

An EKS cluster is billed by the hour: the control plane, the nodes, the NAT gateway and the volumes. Every proof run creates the cluster, runs the checks, records the results and deletes it again, with a budget alarm on the account.
