# Evidence and honest notes

## Render free-tier memory limit
The Render free instance runs out of memory when two models are loaded at the same time (champion and candidate). Because of this, the canary rollout, the rollback and the drift demo were run on a laptop with the SAME Docker image as the live service (http://localhost, dashboard at /dashboard/, Grafana at :3001). The live URL (https://awaazguard-api.onrender.com) is used for live predictions, CI/CD and the registry.

## Outcome: ROLLBACK (a valid, safe result)
- Retraining: v3 was BLOCKED by the red-team gate (candidate red-team EER 0.39 vs champion 0.03) and archived. v4 passed the gate (0.03 vs 0.025) and was registered in Staging.
- Canary at 50%: candidate v4 feedback EER 0.426 vs champion v2 0.306, so the canary flow decided ROLLBACK.
- Registry after rollback: v2 stays Production; v4, v3 and v1 are Archived.
- Drift: monitor loop reported DRIFT (MMD p=0.0050, OOD rate 0.45), shown on the dashboard and in Grafana.

## Screenshots (docs/screenshots)
- ci-green-5-jobs.png, cd-render-actions.png: CI with 5 green jobs and CD to Render
- pr2-gate-blocked.png, pr2-gate-log-blocked.png: PR #2 blocked by the model gate
- branch-protection-rule.png: branch protection on main
- live-prediction-result.png, live-prediction-explanation.png: live prediction with explanation
- operations-before-drift.png, drift-alert-dashboard.png, grafana-drift-local.png: monitoring and drift alert
- prometheus-targets-render.png: Prometheus scraping Render
- dagshub-redteam-v3-blocked.png, dagshub-redteam-v4-pass.png, dagshub-model-versions.png: retraining gate runs and model versions
- render-canary-split-v4.png, render-gateway-unreachable.png: the Render memory problem
- canary-metrics.png, canary-rollback-dashboard.png, canary-rollback-history.png, registry-stages-after-rollback.png: canary and rollback proof
