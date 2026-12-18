/**
 * Checks on what gets published: the files `npm pack` puts in the tarball, and the changelog
 * entry for the version in `package.json`.
 */
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

const root = join(import.meta.dirname, "..");
const pkg = JSON.parse(readFileSync(join(root, "package.json"), "utf8")) as { version: string };
const CHANGELOG = readFileSync(join(root, "CHANGELOG.md"), "utf8");

/** The paths `npm pack` would put in the tarball. `dist/` is there only after a build. */
function packedFiles(): string[] {
  const result = spawnSync("npm", ["pack", "--dry-run", "--json", "--ignore-scripts"], {
    cwd: root,
    encoding: "utf8",
  });
  expect(result.status, result.stderr).toBe(0);
  const [pack] = JSON.parse(result.stdout) as [{ files: { path: string }[] }];
  return pack.files.map((file) => file.path);
}

describe("the packed tarball", () => {
  it("contains only the build output, package.json, README, LICENSE and CHANGELOG", () => {
    const files = packedFiles();
    const topLevel = ["CHANGELOG.md", "LICENSE", "README.md", "package.json"];
    // The build outputs. Before a build none of them exist, so none are required here;
    // `pnpm lint:package` checks the built package itself.
    const build = ["dist/index.js", "dist/index.cjs", "dist/index.d.ts", "dist/index.d.cts"];
    expect(files).toEqual(expect.arrayContaining(topLevel));
    expect(files.filter((file) => !topLevel.includes(file) && !build.includes(file))).toEqual([]);
  });
});

describe("CHANGELOG.md", () => {
  it("has an entry for the package version", () => {
    const version = pkg.version.replaceAll(".", "\\.");
    expect(CHANGELOG).toMatch(new RegExp(`^## \\[${version}\\] - \\d{4}-\\d{2}-\\d{2}$`, "m"));
  });

  it("has a link for every version heading", () => {
    const headings = [...CHANGELOG.matchAll(/^## \[([^\]]+)\]/gm)].map((match) => match[1] ?? "");
    expect(headings).toContain("Unreleased");
    for (const heading of headings) {
      expect(CHANGELOG).toMatch(
        new RegExp(`^\\[${heading.replaceAll(".", "\\.")}\\]: https://github\\.com/`, "m"),
      );
    }
  });

  it("names no matching Python version", () => {
    expect(CHANGELOG).not.toMatch(/Python[^.\n]*\b\d+\.\d+(\.\d+)?\b/);
  });
});

describe("the release workflow", () => {
  const RELEASE = readFileSync(join(root, ".github", "workflows", "release.yml"), "utf8");

  it("publishes the tarball by a path npm reads as a file", () => {
    // npm reads a bare `dir/name.tgz` as GitHub shorthand (`<user>/<repo>`) and tries to clone
    // it, so the tarball path must start with `./` or `/`.
    const publish = RELEASE.split("\n").filter((line) => /^\s*npm publish\b/.test(line));
    expect(publish).toHaveLength(1);
    const target = /^\s*npm publish\s+"?([^"\s]+)/.exec(publish[0] ?? "")?.[1] ?? "";
    expect(target).toMatch(/^(\.\/|\/)/);
  });
});
