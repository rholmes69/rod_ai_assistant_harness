---
name: api_testing
trigger_conditions: ["testing an endpoint", "verifying an API contract", "debugging a failed request", "writing integration tests for an API"]
dependencies: ["service running locally or reachable endpoint", "auth credentials/tokens configured if required"]
---

### Execution Protocol
1. Confirm the target is reachable: a lightweight health/status call before anything else
2. Exercise the endpoint with a minimal request first (happy path) before edge cases
3. Inspect status code, headers, and body shape against the documented/expected contract
4. Test failure modes deliberately (bad auth, malformed payload, missing params)
5. Record any discovered discrepancy between expected and actual behavior in `../lessons.md`

### Notes
- Prefer native tools (`curl`, `httpie`) over custom scripts unless the assertions are complex enough to need one.
- Never send real user credentials or production data in test payloads.
