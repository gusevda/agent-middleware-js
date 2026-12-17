/**
 * Block types that count as thinking.
 *
 * `thinking` and `redacted_thinking` are Anthropic's own blocks. `reasoning` is LangChain's
 * standard block; `@langchain/anthropic` sends it to the API as a signed `thinking` block.
 */
const THINKING_BLOCK_TYPES: ReadonlySet<string> = new Set([
  "thinking",
  "redacted_thinking",
  "reasoning",
]);

/**
 * Types that count as thinking inside a `non_standard` block's `value`.
 *
 * With `outputVersion: "v1"`, `@langchain/core` stores Anthropic redacted thinking as
 * `{ type: "non_standard", value: { type: "redacted_thinking", ... } }`, and
 * `@langchain/anthropic` unwraps it and sends it back to the API.
 */
const NON_STANDARD_THINKING_TYPES: ReadonlySet<string> = new Set(["thinking", "redacted_thinking"]);

function typeOf(value: unknown): string | undefined {
  if (typeof value !== "object" || value === null) {
    return undefined;
  }
  const type: unknown = (value as { type?: unknown }).type;
  return typeof type === "string" ? type : undefined;
}

/**
 * Whether a content block is a thinking block.
 *
 * Content is untrusted: anything that is not an object with a string `type` is not thinking.
 */
export function isThinkingBlock(block: unknown): boolean {
  const type = typeOf(block);
  if (type === undefined) {
    return false;
  }
  if (THINKING_BLOCK_TYPES.has(type)) {
    return true;
  }
  if (type === "non_standard") {
    const valueType = typeOf((block as { value?: unknown }).value);
    return valueType !== undefined && NON_STANDARD_THINKING_TYPES.has(valueType);
  }
  return false;
}
