/**
 * Tests for `scripts/fixture-drift.sh`, which the fixture drift workflow runs to compare the
 * Python repo's agent-view fixtures with the shared copy in `fixtures/shared/agent_view`.
 */
import { spawnSync } from "node:child_process";
import { cpSync, mkdtempSync, readdirSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, beforeEach, describe, expect, it } from "vitest";

const script = join(import.meta.dirname, "..", "scripts", "fixture-drift.sh");
const sharedCopy = join(import.meta.dirname, "fixtures", "shared", "agent_view");

let work: string;
let upstream: string;
let copy: string;

beforeEach(() => {
  work = mkdtempSync(join(tmpdir(), "fixture-drift-"));
  upstream = join(work, "upstream");
  copy = join(work, "copy");
  cpSync(sharedCopy, upstream, { recursive: true });
  cpSync(sharedCopy, copy, { recursive: true });
});

afterEach(() => {
  rmSync(work, { recursive: true, force: true });
});

function runDrift(...args: string[]): { status: number | null; stdout: string } {
  const result = spawnSync("bash", [script, ...args], { encoding: "utf8" });
  return { status: result.status, stdout: result.stdout };
}

describe("fixture-drift.sh", () => {
  it("reports no drift for an identical copy", () => {
    const { status, stdout } = runDrift(upstream, copy);
    expect(status).toBe(0);
    expect(stdout).toContain("No drift");
    expect(stdout).not.toContain("Drift found");
  });

  it("lists a changed file and still exits 0", () => {
    const name = readdirSync(copy).find((file) => file.endsWith(".json"));
    if (name === undefined) throw new Error("no JSON fixtures in the shared copy");
    writeFileSync(join(copy, name), '{"description": "changed"}\n');

    const { status, stdout } = runDrift(upstream, copy);
    expect(status).toBe(0);
    expect(stdout).toContain("Drift found");
    expect(stdout).toContain(`### Changed\n\n- \`${name}\`\n`);
    expect(stdout).not.toContain("Added upstream");
    expect(stdout).not.toContain("Removed upstream");
  });

  it("lists files added and removed upstream", () => {
    writeFileSync(join(upstream, "new_upstream.json"), "{}\n");
    writeFileSync(join(copy, "dropped_upstream.json"), "{}\n");

    const { status, stdout } = runDrift(upstream, copy);
    expect(status).toBe(0);
    expect(stdout).toContain("### Added upstream\n\n- `new_upstream.json`\n");
    expect(stdout).toContain("### Removed upstream\n\n- `dropped_upstream.json`\n");
    expect(stdout).not.toContain("### Changed");
  });

  it("ignores files that are not JSON", () => {
    unlinkSync(join(upstream, "SOURCE"));
    writeFileSync(join(upstream, "notes.txt"), "not a fixture\n");

    const { status, stdout } = runDrift(upstream, copy);
    expect(status).toBe(0);
    expect(stdout).toContain("No drift");
  });

  it("lists every local fixture as removed when the upstream directory is missing", () => {
    rmSync(upstream, { recursive: true });
    const names = readdirSync(copy)
      .filter((file) => file.endsWith(".json"))
      .sort();
    expect(names.length).toBeGreaterThan(0);

    const { status, stdout } = runDrift(upstream, copy);
    expect(status).toBe(0);
    expect(stdout).toContain("Drift found");
    const removedList = names.map((name) => `- \`${name}\`\n`).join("");
    expect(stdout).toContain(`### Removed upstream\n\n${removedList}`);
    expect(stdout).not.toContain("Added upstream");
    expect(stdout).not.toContain("### Changed");
  });

  it("exits 2 on a usage error", () => {
    expect(runDrift(upstream).status).toBe(2);
    expect(runDrift(upstream, join(work, "missing")).status).toBe(2);
    const notADirectory = join(work, "file.json");
    writeFileSync(notADirectory, "{}\n");
    expect(runDrift(notADirectory, copy).status).toBe(2);
  });
});
