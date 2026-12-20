# Repository relations
Repository: tg-lora-public

## tas-repository-standard
- Status: confirmed
- Relationship: consumer/provider; this repository uses the shared TAS standards catalog and pinned maintenance bundle for worker guidance and commit-time checks.
- Responsibility: tg-lora-public owns its goal, milestones, local worker procedure, and repository-specific rules; tas-repository-standard owns the shared catalog, maintenance skill, and commit-guard runner source.
- Canonical sources: tas-repository-standard@1aa386135fb9fc0de84f4c3dc0be733f26af8e83:registry/standards.yaml; tg-lora-public:AGENTS.md; tg-lora-public:COMMIT_GUARD.json
- Change rule: when shared standards or their catalog changes, inspect the linked catalog and apply the pinned repository-standard-maintenance skill; preserve this repository's LOOP, goal, and acceptance rules.
- Evidence: tg-lora-public:AGENTS.md sha256:0fe617066ba9951e067c7cf5ab2e5301e0cde5bbeaee87d58da5f7c10a054fdc
- Evidence: tg-lora-public:docs/GOAL.md sha256:27bb8b522ec19d8b4793c03388eccc449e07fbb78cc6278e6577f4c33fd8ec01
- Evidence: tg-lora-public:docs/DOT.md sha256:d9f8715ac12708a9213fbc5d5880ec40293005ce39c75c68b3f851e856050a9a
- Evidence: tg-lora-public:COMMIT_GUARD.json sha256:1cec5cdfd129803b67e5e68cdadb16680c859c15e2735f8e5a0931d8b026da23
- Evidence: tg-lora-public:tools/commit_guard.py sha256:6500dd9caaecc17fcde89e5e433167c8645f0e13fd98c88f68a4e4da9c2e16ce
