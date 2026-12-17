#!/usr/bin/env node
// Print the newest published version of a package that satisfies a range, as npm resolves
// it. CI resolves each range once and passes the exact version to every later step, so the
// tests, the build and the clean-install check all run against the same release.
//
// Usage: node scripts/resolve-version.mjs <package> <range>
//   e.g. node scripts/resolve-version.mjs @langchain/core ">=1.3.4 <2"
import { execFileSync } from "node:child_process";

const [name, range] = process.argv.slice(2);
if (!name || !range) {
  console.error("usage: resolve-version.mjs <package> <range>");
  process.exit(2);
}

const out = execFileSync("npm", ["view", `${name}@${range}`, "version", "--json"], {
  encoding: "utf8",
});
const parsed = out.trim() === "" ? [] : JSON.parse(out);
const versions = (Array.isArray(parsed) ? parsed : [parsed]).filter(
  (v) => typeof v === "string" && /^\d+\.\d+\.\d+$/.test(v),
);
if (versions.length === 0) {
  console.error(`no release of ${name} satisfies ${range}`);
  process.exit(1);
}

// npm lists versions in publish order, so sort them by number rather than taking the last.
const key = (v) => v.split(".").map(Number);
versions.sort((a, b) => {
  const [x, y] = [key(a), key(b)];
  for (let i = 0; i < 3; i++) {
    if (x[i] !== y[i]) return x[i] - y[i];
  }
  return 0;
});
console.log(versions.at(-1));
