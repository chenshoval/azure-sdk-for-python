---
changeKind: feature
packages:
  - sdk/ai/azure-ai-projects
---

Added `EdgeMafHarness` for managed edge prompt agents. On an enabled subscription, pass the Arc extension's full ARM resource ID as `target` when creating each edge agent version. `agents.get` and `agents.list` expose the same ID as `agent.target.id` when visible; otherwise `agent.target` is `None`.
