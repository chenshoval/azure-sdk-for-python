---
changeKind: feature
packages:
  - sdk/ai/azure-ai-projects
---

Added `EdgeMafHarness` for managed edge prompt agents. On an enabled subscription, pass `target=EdgeAgentTarget(...)` when creating each edge agent version. `agents.get` and `agents.list` expose the registered target ID as `agent.target.id` when the binding is visible; otherwise `agent.target` is `None`.
