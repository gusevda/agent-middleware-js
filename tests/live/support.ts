/**
 * Helpers for the paid tests: the thinking model, a recorder of what the model was sent, and
 * how a step-change run is read.
 *
 * Everything here but `thinkingModel` is free and covered by `tests/liveSupport.test.ts`.
 * `@langchain/anthropic` is imported only inside `thinkingModel`, so loading this module (as
 * the free tests and a skipped paid test do) never loads it.
 */

import { BaseCallbackHandler } from "@langchain/core/callbacks/base";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import type { Serialized } from "@langchain/core/load/serializable";
import { AIMessage, type BaseMessage, SystemMessage } from "@langchain/core/messages";

import { MODEL } from "../../examples/handoffGraph.js";
import { isThinkingBlock } from "../../src/blocks.js";

/** The two ways `@langchain/anthropic` stores a reply's content. */
export const OUTPUT_VERSIONS = ["v0", "v1"] as const;
export type OutputVersion = (typeof OUTPUT_VERSIONS)[number];

/**
 * How many runs a step-change test makes at most before it fails as inconclusive.
 *
 * Haiku 5.5 decides on each turn whether to think, and a step-change run shows something only
 * when triage thought before it transferred.
 */
export const STEP_CHANGE_ATTEMPTS = 5;

/** How long one paid test may take, in milliseconds: a step-change test makes up to 15 calls. */
export const LIVE_TIMEOUT_MS = 600_000;

/**
 * Claude Haiku 5.5 with adaptive thinking at high effort, storing replies as `outputVersion`.
 *
 * Haiku 5.5 takes adaptive thinking only, not a thinking budget. High effort makes it likelier
 * to think on these short turns, and a thinking block in the history is what the 400 needs.
 * `display: "summarized"` returns readable thinking text, for debugging. `maxTokens` leaves
 * room for the thinking: `@langchain/anthropic` defaults to 4,096 for a model it doesn't list.
 */
export async function thinkingModel(outputVersion: OutputVersion): Promise<BaseChatModel> {
  const { ChatAnthropic } = await import("@langchain/anthropic");
  return new ChatAnthropic({
    model: MODEL,
    thinking: { type: "adaptive", display: "summarized" },
    outputConfig: { effort: "high" },
    maxTokens: 16_000,
    outputVersion,
  });
}

/**
 * Record the message list of every chat model call: what the model was actually sent.
 *
 * Middleware changes the request, not the state, so this is where the agent view shows.
 */
export class RequestRecorder extends BaseCallbackHandler {
  name = "RequestRecorder";
  readonly requests: BaseMessage[][] = [];

  override handleChatModelStart(_llm: Serialized, messages: BaseMessage[][]): void {
    for (const request of messages) {
      this.requests.push([...request]);
    }
  }

  /** The requests whose system message starts with `prefix`, in order. */
  withSystemPrefix(prefix: string): BaseMessage[][] {
    return this.requests.filter((request) => systemText(request).startsWith(prefix));
  }
}

function systemText(request: readonly BaseMessage[]): string {
  const first = request[0];
  return first !== undefined && SystemMessage.isInstance(first) ? first.text : "";
}

/** Every thinking or reasoning content block in `messages`. */
export function thinkingBlocks(messages: readonly BaseMessage[]): unknown[] {
  return messages.flatMap((message) => {
    const content: unknown = message.content;
    return Array.isArray(content) ? content.filter(isThinkingBlock) : [];
  });
}

/** One tool call, with the name of the agent whose reply made it. */
export interface RecordedToolCall {
  readonly name: string;
  readonly id: string | undefined;
  readonly args: Record<string, unknown>;
  readonly agent: string | undefined;
}

/** Every tool call of every `AIMessage` in `messages`, in order. */
export function toolCalls(messages: readonly BaseMessage[]): RecordedToolCall[] {
  return messages.flatMap((message) =>
    AIMessage.isInstance(message)
      ? (message.tool_calls ?? []).map((call) => ({
          name: call.name,
          id: call.id,
          args: call.args,
          agent: message.name,
        }))
      : [],
  );
}

export function toolCallNames(messages: readonly BaseMessage[]): string[] {
  return toolCalls(messages).map((call) => call.name);
}

/**
 * Call `attempt` until `conclusive` accepts its result, at most `attempts` times.
 *
 * Return the first conclusive result, or the last result when none was. Only an inconclusive
 * result is retried: an error thrown by `attempt` or `conclusive` propagates at once.
 */
export async function firstConclusive<T>(
  attempt: () => Promise<T>,
  conclusive: (result: T) => boolean,
  attempts: number,
): Promise<T> {
  if (!Number.isInteger(attempts) || attempts < 1) {
    throw new RangeError(`attempts must be at least 1, got ${attempts}`);
  }
  let result = await attempt();
  for (let i = 1; i < attempts; i++) {
    if (conclusive(result)) {
      return result;
    }
    result = await attempt();
  }
  return result;
}

/** What a step-change run without `stripThinkingMiddleware` showed. */
export type StepChange =
  /** The first request after the step change carried triage's thinking and got the 400. */
  | "reproduced"
  /** The first request after the step change carried triage's thinking and was accepted. */
  | "not reproduced"
  /** Triage's thinking did not reach the first request after the step change. */
  | "inconclusive"
  /** The run threw something other than the thinking-signature 400. */
  | "other error";

/**
 * Whether `error`, or an error in its `cause` chain, is the API's 400 for a thinking block
 * bound to a different conversation: the README's "Invalid `signature` in `thinking` block.
 * The block is bound to a different conversation."
 *
 * Other 400s that name a thinking signature, such as a missing one, are not it: they would let
 * the step-change test pass for an unrelated reason, so they count as other errors.
 *
 * It goes by the HTTP status and the message, not by class, so this module needn't load the
 * Anthropic SDK.
 */
export function isSignature400(error: unknown): boolean {
  const seen = new Set<unknown>();
  let current: unknown = error;
  while (typeof current === "object" && current !== null && !seen.has(current)) {
    seen.add(current);
    const { status, message } = current as { status?: unknown; message?: unknown };
    if (status === 400 && typeof message === "string") {
      const text = message.toLowerCase();
      if (
        text.includes("invalid `signature` in `thinking` block") &&
        text.includes("bound to a different conversation")
      ) {
        return true;
      }
    }
    current = (current as { cause?: unknown }).cause;
  }
  return false;
}

/** What identifies a step change in the recorded requests. */
export interface StepChangeOptions {
  /** The start of the system prompt of the step after the change. */
  readonly stepPrompt: string;
  /** The tool whose call changes the step. */
  readonly transferTool: string;
}

/**
 * Classify a step-change run from the requests sent to the model and what it threw.
 *
 * Only the first request after the step change counts: the first one whose system message
 * starts with `stepPrompt`. It must hold the reply calling `transferTool` with a thinking
 * block in it, or the run is inconclusive; a later request with thinking (the new step's own)
 * shows nothing about thinking crossing the step boundary. A run that throws stops at the
 * request it was sending, the last one recorded, so the 400 counts only when that is the first
 * request after the step change. Any error other than the thinking-signature 400 is
 * `"other error"`, for the caller to rethrow.
 */
export function classifyStepChange(
  requests: readonly (readonly BaseMessage[])[],
  error: unknown,
  { stepPrompt, transferTool }: StepChangeOptions,
): StepChange {
  if (error !== undefined && !isSignature400(error)) {
    return "other error";
  }
  const first = requests.findIndex((request) => systemText(request).startsWith(stepPrompt));
  if (first === -1) {
    return "inconclusive";
  }
  const transfers = (requests[first] ?? []).filter((message) =>
    toolCallNames([message]).includes(transferTool),
  );
  if (thinkingBlocks(transfers.slice(-1)).length === 0) {
    return "inconclusive";
  }
  if (error !== undefined && first === requests.length - 1) {
    return "reproduced";
  }
  return "not reproduced";
}

/** A classified step-change run, with the error it threw, if any. */
export interface StepChangeRun {
  readonly outcome: StepChange;
  readonly error: unknown;
}

/**
 * Make one step-change run without `stripThinkingMiddleware` and classify it.
 *
 * `run` gets a recorder for the model calls and returns the final messages. A run that
 * completes must have called `transferTool` exactly once, or this throws at once: a missing
 * transfer is a wrong tool sequence, not an inconclusive run, so it must never be repeated. An
 * error thrown by `run` is caught and classified with the requests.
 */
export async function runStepChange(
  run: (recorder: RequestRecorder) => Promise<readonly BaseMessage[]>,
  options: StepChangeOptions,
): Promise<StepChangeRun> {
  const recorder = new RequestRecorder();
  let error: unknown;
  let messages: readonly BaseMessage[] | undefined;
  try {
    messages = await run(recorder);
  } catch (thrown) {
    error = thrown ?? new Error("the run threw undefined");
  }
  if (messages !== undefined) {
    const transfers = toolCallNames(messages).filter((name) => name === options.transferTool);
    if (transfers.length !== 1) {
      throw new Error(`triage called ${options.transferTool} ${transfers.length} times, not once`);
    }
  }
  return { outcome: classifyStepChange(recorder.requests, error, options), error };
}
