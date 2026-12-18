# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-18

First public release.

### Added

- `stripThinkingMiddleware()` and the pure function `stripThinking(messages)`, which remove
  every thinking block from the messages each model call sees: Anthropic `thinking` and
  `redacted_thinking` blocks, LangChain's standard `reasoning` block, and the `non_standard`
  blocks that wrap Anthropic thinking. Graph state is left untouched, and the input is never
  mutated.
- `viewFor(agentName, messages, { label })`, a pure function that returns one agent's agent
  view of a message history shared by several agents: other agents' tool calls and their
  results are left out and their text replies are labelled, with the `"bracket"` label or a
  label function.
- `agentViewMiddleware(agentName, { label, stripThinking, systemNote })`, which gives each
  `createAgent` agent in a LangGraph.js handoff graph its agent view on every model call:
  `viewFor`, then `stripThinking`, plus a system note that explains the labels. Only the
  request sent to the model changes; agent and parent state keep the original messages.
- The types `AgentViewMiddlewareOptions`, `ViewForOptions` and `Label`.
- ESM and CommonJS builds with type declarations for both. The package has no runtime
  dependencies; `langchain` (`>=1.1.0 <2`) and `@langchain/core` (`>=1.3.4 <2`) are peer
  dependencies, and the code uses no Node-only APIs.
- `examples/handoffGraph.ts`, a triage and billing handoff graph on Claude that uses
  `agentViewMiddleware`, with a smoke test against a fake model.
- A README that covers the problem, the API, the agent view rules, middleware ordering, a
  tested XML label example, the "keep reasoning" setup and prior art.
- Opt-in paid real-model tests on Claude Haiku 5.5 under `outputVersion` `"v0"` and `"v1"`,
  skipped unless `AGENT_MIDDLEWARE_LIVE=1` and `ANTHROPIC_API_KEY` are set, and always
  skipped in CI.
- A release workflow that builds the package tarball and publishes it to npm through trusted
  publishing with provenance, after the maintainer approves the `npm` environment. See
  `RELEASING.md`.

[Unreleased]: https://github.com/gusevda/agent-middleware-js/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/gusevda/agent-middleware-js/releases/tag/v0.1.0
