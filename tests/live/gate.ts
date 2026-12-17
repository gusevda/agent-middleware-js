/**
 * When the paid real-model tests in `tests/live/` may run.
 *
 * They are skipped unless both `AGENT_MIDDLEWARE_LIVE=1` and `ANTHROPIC_API_KEY` are set, and
 * always skipped when `CI` is set to a true value, so a CI job that inherits both variables
 * still can't run them. The README's "Development" section says how to run them and what they
 * cost.
 */

export const LIVE_ENV = "AGENT_MIDDLEWARE_LIVE";
export const KEY_ENV = "ANTHROPIC_API_KEY";
export const CI_ENV = "CI";

const TRUE_VALUES: ReadonlySet<string> = new Set(["1", "true", "yes", "on"]);

export const SKIP_REASON = `paid real-model test: set ${LIVE_ENV}=1 and ${KEY_ENV} to run it`;
export const CI_SKIP_REASON = `paid real-model test: live tests never run in CI (${CI_ENV} is set)`;

/** The environment variables the gate reads, as in `process.env`. */
export type Environment = Readonly<Record<string, string | undefined>>;

/** Whether `CI` is set to a true value (`1`, `true`, `yes` or `on`, any case). */
export function inCi(env: Environment): boolean {
  return TRUE_VALUES.has((env[CI_ENV] ?? "").trim().toLowerCase());
}

/** Whether the paid tests may run: not in CI, `AGENT_MIDDLEWARE_LIVE=1` and a key. */
export function liveEnabled(env: Environment): boolean {
  if (inCi(env)) {
    return false;
  }
  return env[LIVE_ENV] === "1" && Boolean(env[KEY_ENV]);
}

/** Why the paid tests are skipped in `env`. */
export function skipReason(env: Environment): string {
  return inCi(env) ? CI_SKIP_REASON : SKIP_REASON;
}

/**
 * The title of a paid test suite: `name`, followed by why it is skipped when it is.
 *
 * Vitest reports no reason for a suite skipped with `describe.skipIf`, so the reason goes in
 * the title, where every reporter shows it.
 */
export function liveSuiteTitle(name: string, env: Environment): string {
  return liveEnabled(env) ? name : `${name} (skipped: ${skipReason(env)})`;
}
