## graphify

Use `$graphify` in Codex for codebase exploration. The original Graphify 0.9.131
skill and references are in `.codex/skills/graphify/`. If the skill is missing
from the picker, read its `SKILL.md` directly.

- If `graphify` is missing, run `uv tool install 'graphifyy[mcp,pdf,office,sql]==0.9.131'`
  and ensure the directory printed by `uv tool dir --bin` is on PATH.
- From the repository root, run `graphify update .` on first use and after
  code changes. This builds a local code index without an LLM.
- Start with `graphify query "<question>"` or `graphify def NAME` when the
  index exists. Verify important conclusions against current source and tests.
- Keep `graphify-out/` local. Respect `.graphifyignore` and repository privacy
  rules. Get approval before sending project content to external services.
