# Deployment on Google Cloud Run

**Removed on 2026-12-21: nothing is running now.** The CNN service from the `Dockerfile` was deployed as a private Cloud Run service on 2026-12-21. It was a
demo: no users, not production, not managed ML. The broker, the dashboard and the A/B test stayed on the laptop. `ops/check_cloud.py` tested it and saved `results/cloud_check.json`.

| Setting | Value | Why |
|---|---|---|
| Region | asia-south1 (Mumbai) | next to the existing services of the same project |
| Access | private (IAM sign-in needed) | strangers get 401 or 403, and requests refused by IAM are not billed |
| Service account | its own, with no roles and no keys | the project's default account may edit almost everything |
| Instances | minimum 0, maximum 1 | nothing runs without traffic |
| Size | 1 CPU, 512 MiB, CPU only during requests | the container used about 52 MB in the local test |
| Request timeout | 10 seconds | a request takes milliseconds |

## Cost while it was deployed

- **Running it:** within the free allowance at demo traffic (2 million requests, 180,000 vCPU-seconds and 360,000 GiB-seconds per month,
  [pricing](https://cloud.google.com/run/pricing)). The allowance is shared by all projects of the billing account.
- **Image storage:** about 0.01 USD per month. The image takes 0.1 GB at about 0.10 USD per GB, and the free 0.5 GB are already used by another project
  ([pricing](https://cloud.google.com/artifact-registry/pricing)).
- **Spend limit:** a 100 INR monthly budget that detaches billing from the whole project when it is reached. That also stops everything else in the project, and
  it can react late ([Google's note](https://docs.cloud.google.com/billing/docs/how-to/disable-billing-with-notifications)).

## Dataset terms

The AWID3 [home](https://icsdweb.aegean.gr/awid/), [dataset](https://icsdweb.aegean.gr/awid/awid3) and [download](https://icsdweb.aegean.gr/awid/download) pages give no
licence. Whether models trained on it may be shared is therefore not known. That is one more reason to keep the service private.

## Check it (PowerShell)

```powershell
$env:CLOUD_URL = gcloud run services describe wifi-ids-service --region asia-south1 --format "value(status.url)"
```

```powershell
$env:CLOUD_TOKEN = gcloud auth print-identity-token
```

```powershell
.\.venv\Scripts\python.exe ops/check_cloud.py
```

## Take it down

```powershell
gcloud run services delete wifi-ids-service --region asia-south1
```

```powershell
gcloud artifacts repositories delete wifi-ids --location asia-south1
```

```powershell
gcloud iam service-accounts delete wifi-ids-service@<project>.iam.gserviceaccount.com
```
