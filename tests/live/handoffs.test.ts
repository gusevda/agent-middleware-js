/**
 * Paid tests: the handoff graph regressions and the README's example, on Claude Haiku 5.5,
 * under `outputVersion` `"v0"` and `"v1"`.
 *
 * The three regression scenarios as real multi-turn conversations with thinking on, in the
 * example graph (`examples/handoffGraph.ts`) with a thinking model:
 *
 * - the thinking-signature 400 when billing hands back to triage;
 * - agents claiming each other's actions;
 * - the double handoff ("charged twice" after a password question).
 *
 * Then the example graph as the README runs it, with the example's own model settings.
 *
 * They are skipped unless the gate in `./gate.ts` allows them, which it never does in CI. The
 * assertions are structural (which tools were called, how many transfers, no error, what each
 * request to the model held), never the model's exact words.
 */
import process from "node:process";

import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { buildGraph, MODEL, REFUNDED, TURNS } from "../../examples/handoffGraph.js";
import { BRACKET_SYSTEM_NOTE } from "../../src/agentViewMiddleware.js";
import { liveEnabled, liveSuiteTitle } from "./gate.js";
import {
  LIVE_TIMEOUT_MS,
  OUTPUT_VERSIONS,
  type OutputVersion,
  RequestRecorder,
  thinkingBlocks,
  thinkingModel,
  toolCallNames,
  toolCalls,
} from "./support.js";

const TRIAGE = "You are the triage agent";
const BILLING = "You are the billing agent";
const DOUBLE_HANDOFF_TURNS = [
  "How do I reset my password?",
  "I was charged twice for order 42.",
] as const;
const REFUND_NOT_EXERCISED =
  "SCENARIO NOT EXERCISED: billing did not successfully refund order 42 (an issue_refund call " +
  "for order 42 with a non-error result), so this run could not check that triage is not " +
  "shown billing's refund as its own action. Rerun the test.";
const BILLING_DID_NOT_THINK =
  "INCONCLUSIVE: billing did not think, so no billing thinking block was in the history when " +
  "triage was called and this run could not show the 400. Rerun the test.";

interface HandoffValues {
  readonly messages: BaseMessage[];
  readonly activeAgent?: string;
}

/** One run of the example graph with `model`, recording every model request. */
class Conversation {
  readonly recorder = new RequestRecorder();
  readonly graph: ReturnType<typeof buildGraph>;
  readonly config: {
    configurable: { thread_id: string };
    callbacks: RequestRecorder[];
  };

  constructor(model: BaseChatModel, threadId: string) {
    this.graph = buildGraph(model);
    this.config = { configurable: { thread_id: threadId }, callbacks: [this.recorder] };
  }

  /** Send a user turn and return the reply that ends it. */
  async say(text: string): Promise<BaseMessage | undefined> {
    const result = await this.graph.invoke({ messages: [new HumanMessage(text)] }, this.config);
    return (result.messages as BaseMessage[]).at(-1);
  }

  async values(): Promise<HandoffValues> {
    return (await this.graph.getState(this.config)).values as HandoffValues;
  }
}

function aiTexts(request: readonly BaseMessage[]): string[] {
  return request.filter((m) => AIMessage.isInstance(m)).map((m) => m.text);
}

/** Billing called `issue_refund` for order 42 and the tool reported a refund, not an error. */
function refundedOrder42(messages: readonly BaseMessage[]): boolean {
  const refundIds = new Set(
    toolCalls(messages)
      .filter((c) => c.agent === "billing" && c.name === "issue_refund" && c.args.orderId === 42)
      .map((c) => c.id),
  );
  const refunded = messages.some(
    (m) =>
      ToolMessage.isInstance(m) &&
      refundIds.has(m.tool_call_id) &&
      m.status !== "error" &&
      m.text.startsWith("Refunded "),
  );
  return refunded && REFUNDED.has(42);
}

function expectNoThinkingSent(recorder: RequestRecorder): void {
  expect(recorder.requests.length, "no model request was recorded").toBeGreaterThan(0);
  for (const request of recorder.requests) {
    expect(thinkingBlocks(request), "a thinking block was sent to the model").toEqual([]);
  }
}

/** The request holds no other agent's tool call. */
function expectOnlyOwnToolCalls(request: readonly BaseMessage[], agent: string): void {
  const others = toolCalls(request).filter((c) => c.agent !== agent);
  expect(others, `${agent} was sent another agent's tool calls`).toEqual([]);
}

function toolResultIds(request: readonly BaseMessage[]): Set<string> {
  return new Set(request.filter((m) => ToolMessage.isInstance(m)).map((m) => m.tool_call_id));
}

async function backAndForth(outputVersion: OutputVersion, name: string): Promise<Conversation> {
  const conversation = new Conversation(await thinkingModel(outputVersion), name);
  for (const text of TURNS) {
    await conversation.say(text);
  }
  return conversation;
}

describe.skipIf(!liveEnabled(process.env))(
  liveSuiteTitle(`paid: handoff graph on ${MODEL}`, process.env),
  { timeout: LIVE_TIMEOUT_MS },
  () => {
    beforeEach(() => {
      REFUNDED.clear();
    });

    afterEach(() => {
      REFUNDED.clear();
    });

    describe.each(OUTPUT_VERSIONS)("outputVersion %s", (outputVersion) => {
      it("regression: no thinking-signature 400 when billing hands back to triage", async () => {
        // A 400 would throw here.
        const conversation = await backAndForth(outputVersion, `400-${outputVersion}`);

        const values = await conversation.values();
        const names = toolCallNames(values.messages);
        expect(names.filter((n) => n === "transfer_to_billing")).toHaveLength(1);
        expect(names.filter((n) => n === "transfer_to_triage")).toHaveLength(1);
        expect(values.activeAgent).toBe("triage");
        const last = values.messages.at(-1);
        expect(last !== undefined && AIMessage.isInstance(last)).toBe(true);
        expect((last as AIMessage).name).toBe("triage");
        expect((last as AIMessage).tool_calls ?? []).toEqual([]);

        const billingThought = values.messages.filter(
          (m) => AIMessage.isInstance(m) && m.name === "billing" && thinkingBlocks([m]).length > 0,
        );
        expect(billingThought.length, BILLING_DID_NOT_THINK).toBeGreaterThan(0);
        // Triage was called after billing thought, and nothing it was sent held a thinking block.
        expect(conversation.recorder.withSystemPrefix(TRIAGE).length).toBeGreaterThanOrEqual(2);
        expectNoThinkingSent(conversation.recorder);
      });

      it("regression: each agent is sent only its own actions", async () => {
        const conversation = await backAndForth(outputVersion, `claims-${outputVersion}`);
        const { messages } = await conversation.values();
        const calls = toolCalls(messages);
        const triageCalls = new Set(calls.filter((c) => c.agent === "triage").map((c) => c.id));
        const billingCalls = new Set(calls.filter((c) => c.agent === "billing").map((c) => c.id));
        expect(triageCalls.size).toBeGreaterThan(0);
        expect(refundedOrder42(messages), REFUND_NOT_EXERCISED).toBe(true);

        const triageRequests = conversation.recorder.withSystemPrefix(TRIAGE);
        const billingRequests = conversation.recorder.withSystemPrefix(BILLING);
        expect(triageRequests.length).toBeGreaterThan(0);
        expect(billingRequests.length).toBeGreaterThan(0);
        for (const request of triageRequests) {
          expect(request[0]?.text).toContain(BRACKET_SYSTEM_NOTE);
          expectOnlyOwnToolCalls(request, "triage");
          const sent = [...toolResultIds(request)].filter((id) => billingCalls.has(id));
          expect(sent, "triage was sent billing's tool results").toEqual([]);
        }
        for (const request of billingRequests) {
          expect(request[0]?.text).toContain(BRACKET_SYSTEM_NOTE);
          expectOnlyOwnToolCalls(request, "billing");
          const sent = [...toolResultIds(request)].filter((id) => triageCalls.has(id));
          expect(sent, "billing was sent triage's tool results").toEqual([]);
        }

        // After the handoff back, triage sees billing's text replies, labelled.
        const afterHandoff = triageRequests.at(-1) ?? [];
        expect(aiTexts(afterHandoff).some((t) => t.startsWith("[billing agent]: "))).toBe(true);
        const lastSent = afterHandoff.at(-1);
        expect(lastSent !== undefined && HumanMessage.isInstance(lastSent)).toBe(true);
        expect(lastSent?.text).toBe(TURNS[1]);
        expectNoThinkingSent(conversation.recorder);
      });

      it("regression: the double handoff (charged twice after a password question)", async () => {
        const model = await thinkingModel(outputVersion);
        const conversation = new Conversation(model, `double-${outputVersion}`);

        await conversation.say(DOUBLE_HANDOFF_TURNS[0]);
        const afterFirst = await conversation.values();
        expect(toolCallNames(afterFirst.messages), "triage did not answer by itself").toEqual([]);
        await conversation.say(DOUBLE_HANDOFF_TURNS[1]);

        const values = await conversation.values();
        const names = toolCallNames(values.messages);
        expect(names.filter((n) => n === "transfer_to_billing")).toHaveLength(1);
        expect(names.filter((n) => n === "transfer_to_triage")).toHaveLength(0);
        expect(values.activeAgent).toBe("billing");
        expect(values.messages.at(-1)?.name).toBe("billing");

        // Billing's first request: the password exchange with triage's reply labelled, then the
        // new question; triage's transfer and its result are left out.
        const firstBilling = conversation.recorder.withSystemPrefix(BILLING)[0] ?? [];
        expect(firstBilling.length).toBeGreaterThan(0);
        expectOnlyOwnToolCalls(firstBilling, "billing");
        expect(firstBilling.some((m) => ToolMessage.isInstance(m))).toBe(false);
        expect(aiTexts(firstBilling).some((t) => t.startsWith("[triage agent]: "))).toBe(true);
        const lastSent = firstBilling.at(-1);
        expect(lastSent !== undefined && HumanMessage.isInstance(lastSent)).toBe(true);
        expect(lastSent?.text).toBe(DOUBLE_HANDOFF_TURNS[1]);
        expectNoThinkingSent(conversation.recorder);
      });

      it("the example graph runs both turns with the example's model settings", async () => {
        // The example's own model (`defaultModel` in `examples/handoffGraph.ts`), with the
        // output version set: for v0, the same settings as `main` uses.
        const { ChatAnthropic } = await import("@langchain/anthropic");
        const conversation = new Conversation(
          new ChatAnthropic({ model: MODEL, outputVersion }),
          `example-${outputVersion}`,
        );

        const first = await conversation.say(TURNS[0]);
        const second = await conversation.say(TURNS[1]);

        // Billing answers "charged twice", triage the password question.
        expect(first?.name).toBe("billing");
        expect(first?.text).not.toBe("");
        expect(second?.name).toBe("triage");
        expect(second?.text).not.toBe("");
        expect((await conversation.values()).activeAgent).toBe("triage");
      });
    });
  },
);
