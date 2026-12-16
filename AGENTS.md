## Agent skills

### Issue tracker

GitHub. See `docs/agents/issue-tracker.md`.

### Triage labels

needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

single-context. See `docs/agents/domain.md`.

### Code navigation

- Use Serena MCP for semantic Python code navigation when it is installed and enabled.
- Otherwise, use the available code-navigation tools and native search.what does serena mcp server do? What is it used for?
- Prefer symbol lookup and reference search over reading entire files.
- Use call hierarchy and dependency analysis when tracing execution.
- Use native grep/glob for text searches and filesystem discovery.
- Use serena mcp server for repository for navigating, editing and refactoring code

### PDF file processing

 - For extracting information from pdf documents use the pdf mcp server.

### Subagent delegations

Delegate by role:

* implementation → `coder`
* code review → `code-reviewer`
* water-distribution science and hydraulic modelling → `water-scientist`
* manuscript review → `paper-reviewer`
* documentation (Sphinx/reStructuredText) → `sphinx-docs-writer`
* manuscript and paper writing → `publication-writer`

Model routing is advisory, not enforced. Prefer the role agent above. When a specific model is required, delegate directly to `escalation-cheap` (cheap fallback), `escalation-language` (high-effort GPT-6 Luna, for writing agents), or `escalation-main` (inherits the current main session model). For a hard per-task override, use `/main-worker` (current main model) or `/luna-worker` (GPT-6 Luna `#high`).

Escalation ladders: non-writing agents use `primary → escalation-cheap → escalation-main`; writing agents use `primary → escalation-cheap → escalation-language → escalation-main`. If `escalation-main`'s inherited model also fails, stop and report rather than cycling.

### Workflow guidelines

Follow the workflow given in `WORKFLOW_GUIDELINES.md`.
If you feel like the feature is too small to implement the entire workflow, i.e. that it would be an overkill, **always ask** first before making the decision.

### Pipeline

Use `grill-with-docs` first to create a common understanding, then `to-spec` to create a specification, later `to-tickets` to create tickets and finally `implement` to implement the specification to progressively close the issues and tickets. Finally make a pull request with `no-mistakes`.
