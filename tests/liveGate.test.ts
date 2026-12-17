/**
 * The paid tests in `tests/live/` are skipped unless they are switched on.
 *
 * These tests are free. The gate function is checked directly, then Vitest runs `tests/live/`
 * in a child process with the switch off in each way it can be off, and every paid test must
 * be collected and skipped. Without the gate the paid tests would run and fail, so these tests
 * would fail too. One way it is off is `CI=true` with both live variables set: paid tests never
 * run in CI.
 *
 * The child process gets no real key, and its Anthropic base URL points at a closed local
 * port, so even a broken gate can't send a request to the API. It doesn't inherit `CI`; a case
 * that needs it sets it.
 */
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import process from "node:process";

import { describe, expect, it } from "vitest";

import {
  CI_ENV,
  CI_SKIP_REASON,
  type Environment,
  inCi,
  KEY_ENV,
  LIVE_ENV,
  liveEnabled,
  liveSuiteTitle,
  SKIP_REASON,
  skipReason,
} from "./live/gate.js";

const ROOT = join(import.meta.dirname, "..");
const VITEST = join(ROOT, "node_modules", "vitest", "vitest.mjs");
const CLOSED_PORT_URL = "http://127.0.0.1:9";
const FAKE_KEY = "not-a-real-key";
const DROPPED_PREFIXES = ["ANTHROPIC_", "AGENT_MIDDLEWARE_", "LANGSMITH_", "LANGCHAIN_", "VITEST"];
/** The paid tests: 4 handoff tests and 2 step-change tests, each under v0 and v1. */
const PAID_TESTS = 12;

describe("the paid-test gate", () => {
  it.each<[Environment, boolean]>([
    [{}, false],
    [{ [LIVE_ENV]: "1" }, false],
    [{ [KEY_ENV]: FAKE_KEY }, false],
    [{ [LIVE_ENV]: "1", [KEY_ENV]: "" }, false],
    [{ [LIVE_ENV]: "0", [KEY_ENV]: FAKE_KEY }, false],
    [{ [LIVE_ENV]: "true", [KEY_ENV]: FAKE_KEY }, false],
    [{ [LIVE_ENV]: "1", [KEY_ENV]: FAKE_KEY }, true],
    [{ [LIVE_ENV]: "1", [KEY_ENV]: FAKE_KEY, [CI_ENV]: "true" }, false],
    [{ [LIVE_ENV]: "1", [KEY_ENV]: FAKE_KEY, [CI_ENV]: "TRUE" }, false],
    [{ [LIVE_ENV]: "1", [KEY_ENV]: FAKE_KEY, [CI_ENV]: "1" }, false],
    [{ [LIVE_ENV]: "1", [KEY_ENV]: FAKE_KEY, [CI_ENV]: " yes " }, false],
    [{ [LIVE_ENV]: "1", [KEY_ENV]: FAKE_KEY, [CI_ENV]: "on" }, false],
    [{ [LIVE_ENV]: "1", [KEY_ENV]: FAKE_KEY, [CI_ENV]: "false" }, true],
    [{ [LIVE_ENV]: "1", [KEY_ENV]: FAKE_KEY, [CI_ENV]: "" }, true],
  ])("liveEnabled(%o) is %s", (env, enabled) => {
    expect(liveEnabled(env)).toBe(enabled);
  });

  it("gives the CI reason only in CI", () => {
    expect(inCi({ [CI_ENV]: "true" })).toBe(true);
    expect(skipReason({ [CI_ENV]: "true", [LIVE_ENV]: "1", [KEY_ENV]: FAKE_KEY })).toBe(
      CI_SKIP_REASON,
    );
    expect(skipReason({})).toBe(SKIP_REASON);
  });

  it("puts the skip reason in a skipped suite's title only", () => {
    expect(liveSuiteTitle("paid", {})).toBe(`paid (skipped: ${SKIP_REASON})`);
    expect(liveSuiteTitle("paid", { [LIVE_ENV]: "1", [KEY_ENV]: FAKE_KEY })).toBe("paid");
  });
});

interface JsonReport {
  readonly numTotalTests: number;
  readonly numPendingTests: number;
  readonly testResults: readonly {
    readonly assertionResults: readonly { readonly fullName: string; readonly status: string }[];
  }[];
}

/** Run Vitest on `tests/live/` in a child process that can't reach the API; return its report. */
function runLiveSuite(extraEnv: Environment): JsonReport {
  const env: Record<string, string> = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (value !== undefined && key !== CI_ENV && !DROPPED_PREFIXES.some((p) => key.startsWith(p))) {
      env[key] = value;
    }
  }
  Object.assign(env, {
    ANTHROPIC_API_URL: CLOSED_PORT_URL,
    ANTHROPIC_BASE_URL: CLOSED_PORT_URL,
    ...extraEnv,
  });
  const dir = mkdtempSync(join(tmpdir(), "live-gate-"));
  try {
    const outputFile = join(dir, "report.json");
    const completed = spawnSync(
      process.execPath,
      // The trailing slash keeps this file, `tests/liveGate.test.ts`, out of the child run.
      [VITEST, "run", "tests/live/", "--reporter=json", `--outputFile=${outputFile}`],
      { cwd: ROOT, env, encoding: "utf8", timeout: 120_000 },
    );
    expect(completed.status, `${completed.stdout}\n${completed.stderr}`).toBe(0);
    return JSON.parse(readFileSync(outputFile, "utf8")) as JsonReport;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

describe("the paid tests", () => {
  it.each<[string, Environment, string]>([
    ["neither variable", {}, SKIP_REASON],
    ["only AGENT_MIDDLEWARE_LIVE=1", { [LIVE_ENV]: "1" }, SKIP_REASON],
    ["only the key", { [KEY_ENV]: FAKE_KEY }, SKIP_REASON],
    ["AGENT_MIDDLEWARE_LIVE=0 with a key", { [LIVE_ENV]: "0", [KEY_ENV]: FAKE_KEY }, SKIP_REASON],
    [
      "both variables in CI",
      { [LIVE_ENV]: "1", [KEY_ENV]: FAKE_KEY, [CI_ENV]: "true" },
      CI_SKIP_REASON,
    ],
  ])("are all collected and skipped with %s", { timeout: 180_000 }, (_case, extraEnv, reason) => {
    const report = runLiveSuite(extraEnv);

    expect(report.numTotalTests).toBe(PAID_TESTS);
    expect(report.numPendingTests).toBe(PAID_TESTS);
    const results = report.testResults.flatMap((file) => file.assertionResults);
    expect(results).toHaveLength(PAID_TESTS);
    for (const result of results) {
      expect(result.status).toBe("skipped");
      expect(result.fullName).toContain(`(skipped: ${reason})`);
    }
  });
});
