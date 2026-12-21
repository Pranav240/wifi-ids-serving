# Deployment proposal (nothing has been deployed)

**What it would be:** the CNN service from the `Dockerfile` as one Google Cloud Run service. It would be a demo of cloud deployment, not production and not managed
ML. The broker, the dashboard and the A/B test stay on the laptop.

**Can it be free?** Probably 0 USD at demo traffic, but Google does not promise it.

- Cloud Run gives 2 million requests, 180,000 vCPU-seconds and 360,000 GiB-seconds per month for free with request-based billing. The allowance is shared by
  all projects on the same billing account, so GovernedDesk's use counts too ([pricing](https://cloud.google.com/run/pricing)).
- Google Cloud needs a billing account, and that needs a card. No new card details are needed if an existing billing account is used.
- **What could cost money:** stored container images, internet traffic out of the region, and somebody else sending many requests. Image storage prices were not checked.

**Is there a spend cap?** A normal budget only sends e-mails. It does not stop spending
([budgets](https://docs.cloud.google.com/billing/docs/how-to/budgets)). Billing can be switched off automatically when a budget is reached, but Google says that this can come too late
([how](https://docs.cloud.google.com/billing/docs/how-to/disable-billing-with-notifications)). Google also has spend caps in preview; whether they cover Cloud Run was not checked.

**Settings that keep the risk small**

| Setting | Value | Why |
|---|---|---|
| Access | private (IAM sign-in needed) | requests refused by IAM are not billed |
| Instances | minimum 0, maximum 1 | nothing runs without traffic, and one instance is the most that can be billed |
| Size | 1 vCPU, 512 MiB | the container used about 52 MB in the local test |
| Request timeout | 10 seconds | a request takes milliseconds |
| Budget | 1 USD with e-mail alerts at 50%, 90% and 100% | early warning, not a cap |
| Images | keep only the newest | less storage |

**Before a yes:** check that the AWID3 terms allow hosting a model trained on it.
