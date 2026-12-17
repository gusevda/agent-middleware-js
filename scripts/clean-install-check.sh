#!/usr/bin/env bash
# Install the packed package the way a user would, into an empty directory with no lockfile,
# beside the given langchain and @langchain/core, then import it with `import` and `require`.
#
# Usage: scripts/clean-install-check.sh <langchain-spec> <core-spec>
#   e.g. scripts/clean-install-check.sh 1.1.0 1.3.4
#        scripts/clean-install-check.sh ">=1.1.0 <2" ">=1.3.4 <2"
#
# An exact version (such as 1.3.4) must be the one installed, or the check fails. CI passes
# exact versions from scripts/resolve-version.mjs. Run `pnpm build` first. npm runs with --strict-peer-deps, so a peer range conflict anywhere
# in the tree fails the check instead of printing a warning.
set -euo pipefail

langchain_spec="${1:?langchain version or range}"
core_spec="${2:?@langchain/core version or range}"

repo="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

tarball="$(cd "$repo" && npm pack --silent --pack-destination "$work")"

cd "$work"
printf '{ "name": "clean-install-check", "private": true }\n' > package.json
npm install --no-audit --no-fund --ignore-scripts --strict-peer-deps --no-package-lock \
  "./$tarball" "langchain@$langchain_spec" "@langchain/core@$core_spec"

# Print the installed versions. An exact version must be the one installed.
node -e '
const specs = { langchain: process.argv[1], "@langchain/core": process.argv[2] };
for (const [name, spec] of Object.entries(specs)) {
  const installed = require(`${name}/package.json`).version;
  console.log(name, installed);
  if (/^\d+\.\d+\.\d+$/.test(spec) && installed !== spec) {
    console.error(`expected ${name}@${spec}, installed ${installed}`);
    process.exit(1);
  }
}' "$langchain_spec" "$core_spec"

cat > check.mjs <<'EOF'
import { AIMessage } from "@langchain/core/messages";
import { stripThinking, stripThinkingMiddleware } from "agent-middleware";

const [message] = stripThinking([
  new AIMessage({ content: [{ type: "thinking", thinking: "x", signature: "s" }, { type: "text", text: "hi" }] }),
]);
if (JSON.stringify(message.content) !== '[{"type":"text","text":"hi"}]') throw new Error("ESM: strip failed");
if (stripThinkingMiddleware().name !== "StripThinkingMiddleware") throw new Error("ESM: bad middleware");
console.log("ESM import ok");
EOF
node check.mjs

cat > check.cjs <<'EOF'
const { AIMessage } = require("@langchain/core/messages");
const { stripThinking, stripThinkingMiddleware } = require("agent-middleware");

const [message] = stripThinking([
  new AIMessage({ content: [{ type: "redacted_thinking", data: "x" }, { type: "text", text: "hi" }] }),
]);
if (JSON.stringify(message.content) !== '[{"type":"text","text":"hi"}]') throw new Error("CJS: strip failed");
if (stripThinkingMiddleware().name !== "StripThinkingMiddleware") throw new Error("CJS: bad middleware");
console.log("CJS require ok");
EOF
node check.cjs
