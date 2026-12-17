import {
  AIMessage,
  type AIMessageFields,
  type BaseMessage,
  ToolMessage,
} from "@langchain/core/messages";

import { isThinkingBlock } from "./blocks.js";

/** How another agent's reply is labelled: `"bracket"` or a function `(name, text) => string`. */
export type Label = "bracket" | ((name: string, text: string) => string);

/** Options for {@link viewFor}. */
export interface ViewForOptions {
  /** How another agent's reply is labelled. Defaults to `"bracket"`. */
  readonly label?: Label;
}

/** Who an unnamed `AIMessage` is attributed to. A function label gets it as the name. */
const UNNAMED_AGENT = "another agent";

/**
 * The name `createAgent` stamps on the replies of an agent created without `name`. It counts
 * as no name.
 */
const DEFAULT_MODEL_NAME = "model";

/**
 * Where the "unnamed warning emitted" flag lives. It is on `globalThis` under a registered
 * symbol, not in a module variable, so that the ESM and CJS builds loaded in one process share
 * it and the warning is emitted at most once per process.
 */
const WARNED_UNNAMED = Symbol.for("agent-middleware.viewFor.unnamedWarned");

const sharedState = globalThis as unknown as Record<symbol, unknown>;

/** Forget that the unnamed-`AIMessage` warning was emitted. For tests only; not exported. */
export function resetUnnamedWarning(): void {
  delete sharedState[WARNED_UNNAMED];
}

type BlockKind = "text" | "thinking" | "other";

/** Classify one content block. Its fields are checked before use: content is untrusted. */
function blockKind(block: unknown): BlockKind {
  if (typeof block === "string") {
    return "text";
  }
  if (isThinkingBlock(block)) {
    return "thinking";
  }
  if (typeof block !== "object" || block === null) {
    return "other";
  }
  const fields = block as { type?: unknown; text?: unknown };
  return fields.type === "text" && typeof fields.text === "string" ? "text" : "other";
}

function blocksOf(message: AIMessage): unknown[] | undefined {
  const content: unknown = message.content;
  return Array.isArray(content) ? (content as unknown[]) : undefined;
}

/** Whether rule 3 applies: some text, and nothing but text and thinking blocks. */
function isTextReply(message: AIMessage): boolean {
  const content: unknown = message.content;
  if (typeof content === "string") {
    return content !== "";
  }
  const blocks = blocksOf(message);
  if (blocks === undefined) {
    return false;
  }
  const kinds = blocks.map(blockKind);
  return kinds.includes("text") && !kinds.includes("other");
}

/** The joined text of a text reply: string content, string items and `text` blocks. */
function textOf(message: AIMessage): string {
  const content: unknown = message.content;
  if (typeof content === "string") {
    return content;
  }
  let text = "";
  for (const block of blocksOf(message) ?? []) {
    if (typeof block === "string") {
      text += block;
    } else if (blockKind(block) === "text") {
      text += (block as { text: string }).text;
    }
  }
  return text;
}

/**
 * The content of a relabelled text reply, given its labelled text.
 *
 * Without thinking blocks it is the labelled string. Otherwise the thinking blocks stay, as
 * copies and in order, and the text becomes one labelled `text` block at the position of the
 * first text.
 */
function relabelledContent(message: AIMessage, labelled: string): AIMessage["content"] {
  const blocks = blocksOf(message);
  if (blocks === undefined || blocks.every((block) => blockKind(block) === "text")) {
    return labelled;
  }
  const result: unknown[] = [];
  let textPlaced = false;
  for (const block of blocks) {
    if (blockKind(block) === "thinking") {
      result.push(structuredClone(block));
    } else if (!textPlaced) {
      result.push({ type: "text", text: labelled });
      textPlaced = true;
    }
  }
  return result as AIMessage["content"];
}

/** The string ids of a message's tool calls and invalid tool calls. */
function callIds(message: AIMessage): string[] {
  const ids: string[] = [];
  for (const calls of [message.tool_calls as unknown, message.invalid_tool_calls as unknown]) {
    if (!Array.isArray(calls)) {
      continue;
    }
    for (const call of calls as unknown[]) {
      if (typeof call === "object" && call !== null) {
        const id: unknown = (call as { id?: unknown }).id;
        if (typeof id === "string") {
          ids.push(id);
        }
      }
    }
  }
  return ids;
}

function hasCalls(message: AIMessage): boolean {
  const toolCalls: unknown = message.tool_calls;
  const invalidToolCalls: unknown = message.invalid_tool_calls;
  return (
    (Array.isArray(toolCalls) && toolCalls.length > 0) ||
    (Array.isArray(invalidToolCalls) && invalidToolCalls.length > 0)
  );
}

/**
 * The name to label a message with, or `undefined` when it counts as unnamed: a missing or
 * empty `name`, or `"model"`, which `createAgent` stamps on an agent created without `name`.
 */
function labelName(message: AIMessage): string | undefined {
  const name: unknown = message.name;
  if (typeof name !== "string" || name === "" || name === DEFAULT_MODEL_NAME) {
    return undefined;
  }
  return name;
}

/** A label resolved to a function. An unnamed message gets `undefined` as its name. */
export type ResolvedLabel = (name: string | undefined, text: string) => string;

/** Resolve `label` to a function, or throw `TypeError` if it is not a valid label. */
export function resolveLabel(label: unknown): ResolvedLabel {
  if (label === "bracket") {
    return (name, text) => `[${name === undefined ? UNNAMED_AGENT : `${name} agent`}]: ${text}`;
  }
  if (typeof label === "function") {
    const custom = label as (name: string, text: string) => unknown;
    return (name, text) => String(custom(name ?? UNNAMED_AGENT, text));
  }
  const got = typeof label === "string" ? JSON.stringify(label) : typeof label;
  throw new TypeError(`label must be "bracket" or a function (name, text) => string, got ${got}`);
}

/** The text of the unnamed-`AIMessage` warning. It names message ids, never their content. */
export function unnamedWarningText(
  agentName: string,
  messageIds: readonly (string | undefined)[],
): string {
  const ids = messageIds.map((id) => (id === undefined ? "undefined" : JSON.stringify(id)));
  return (
    `Agent view for ${JSON.stringify(agentName)}: AIMessage(s) with no name (id ${ids.join(", ")}) ` +
    `were labelled as ${JSON.stringify(UNNAMED_AGENT)}. Give every agent a name, for example ` +
    "createAgent({ name: ... })."
  );
}

/**
 * Return the agent view of a shared message history for the agent named `agentName`.
 *
 * Attribution comes from `AIMessage.name`. Rules, in order:
 *
 * 1. An `AIMessage` named `agentName` stays unchanged.
 * 2. An `AIMessage` with another name or no name and any `tool_calls` or `invalid_tool_calls`
 *    is dropped, text included, and its string call ids are remembered.
 * 3. An `AIMessage` with another name or no name and text content becomes a new `AIMessage`
 *    whose content is the label applied to its text, keeping `name` and `id`. Text content
 *    means some text and no blocks other than text and thinking. Without thinking blocks, the
 *    new content is the labelled string. With them, they stay unchanged and in order, and the
 *    text becomes one labelled `text` block at the position of the first text.
 * 4. A `ToolMessage` answering a remembered call is dropped.
 * 5. Everything else passes through unchanged, including another agent's reply that is not
 *    text content (an image or other block, only thinking, empty).
 *
 * A missing or empty `name`, or `"model"` (what `createAgent` stamps on an agent created
 * without `name`), counts as no name, after rule 1. An unnamed reply is labelled
 * `another agent`, and a `console.warn` naming the agent and the message ids (never their
 * content) is emitted at most once per process.
 *
 * `label` is `"bracket"` (`[<name> agent]: <text>`) or a function `(name, text) => string`;
 * anything else throws `TypeError`. The function is pure: it returns a new array and never
 * mutates its input. It does not strip thinking blocks; use `stripThinking` for that.
 */
export function viewFor(
  agentName: string,
  messages: readonly BaseMessage[],
  { label = "bracket" }: ViewForOptions = {},
): BaseMessage[] {
  const { view, unnamedIds } = buildView(agentName, messages, resolveLabel(label));
  if (unnamedIds.length > 0 && sharedState[WARNED_UNNAMED] !== true) {
    sharedState[WARNED_UNNAMED] = true;
    console.warn(unnamedWarningText(agentName, unnamedIds));
  }
  return view;
}

/** The result of {@link buildView}. */
export interface BuiltView {
  /** The agent view. */
  readonly view: BaseMessage[];
  /** The ids of the unnamed `AIMessage`s that were labelled, `undefined` for a missing id. */
  readonly unnamedIds: (string | undefined)[];
}

/**
 * Build the agent view by the rules of {@link viewFor}, without emitting any warning. The
 * caller decides when to warn about `unnamedIds`.
 */
export function buildView(
  agentName: string,
  messages: readonly BaseMessage[],
  applyLabel: ResolvedLabel,
): BuiltView {
  const droppedCallIds = new Set<string>();
  const unnamedIds: (string | undefined)[] = [];
  const view: BaseMessage[] = [];

  for (const message of messages) {
    if (AIMessage.isInstance(message)) {
      if (message.name === agentName) {
        view.push(message);
        continue;
      }
      if (hasCalls(message)) {
        for (const id of callIds(message)) {
          droppedCallIds.add(id);
        }
        continue;
      }
      if (!isTextReply(message)) {
        view.push(message);
        continue;
      }
      const name = labelName(message);
      if (name === undefined) {
        // An id is untrusted: anything but a string is reported as missing, never serialized.
        const id: unknown = message.id;
        unnamedIds.push(typeof id === "string" ? id : undefined);
      }
      const fields: AIMessageFields = {
        content: relabelledContent(message, applyLabel(name, textOf(message))),
      };
      if (message.name !== undefined) {
        fields.name = message.name;
      }
      if (message.id !== undefined) {
        fields.id = message.id;
      }
      view.push(new AIMessage(fields));
      continue;
    }
    if (ToolMessage.isInstance(message)) {
      const toolCallId: unknown = message.tool_call_id;
      if (typeof toolCallId === "string" && droppedCallIds.has(toolCallId)) {
        continue;
      }
    }
    view.push(message);
  }
  return { view, unnamedIds };
}
