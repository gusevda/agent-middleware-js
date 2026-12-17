/**
 * Free tests for the helpers of the paid tests in `tests/live/support.ts`: how the step-change
 * tests repeat inconclusive runs (`firstConclusive`) and how they read a run
 * (`classifyStepChange`, `runStepChange`, `isSignature400`).
 *
 * The paid step-change test runs without `stripThinkingMiddleware` and must tell three results
 * apart: the thinking-signature 400 reproduced, not reproduced, or inconclusive. These tests
 * feed it hand-written requests and errors, so they need no model and no key.
 */
import {
  AIMessage,
  type BaseMessage,
  HumanMessage,
  SystemMessage,
  ToolMessage,
} from "@langchain/core/messages";
import { describe, expect, it } from "vitest";

import {
  classifyStepChange,
  firstConclusive,
  isSignature400,
  RequestRecorder,
  runStepChange,
  STEP_CHANGE_ATTEMPTS,
  type StepChange,
  type StepChangeRun,
  thinkingBlocks,
  toolCalls,
} from "./live/support.js";

const TRIAGE = "You are the triage step.";
const BILLING = "You are the billing step.";
const TRANSFER = "transfer_to_billing";
const OPTIONS = { stepPrompt: BILLING, transferTool: TRANSFER } as const;
const REQUEST = new HumanMessage("I was charged twice for order 42.");

/** The thinking shapes of both output versions. */
const THINKING = {
  v0: { type: "thinking", thinking: "A refund, so billing.", signature: "sig-a" },
  v1: { type: "reasoning", reasoning: "A refund, so billing.", signature: "sig-a" },
} as const;

/** An error shaped like the Anthropic SDK's, which `@langchain/anthropic` rethrows. */
function apiError(status: number, message: string): Error {
  return Object.assign(new Error(message), { status });
}

const SIGNATURE_400 = apiError(
  400,
  "400 messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a " +
    "different conversation.",
);

/** A 400 naming a thinking block's signature that is not the conversation binding mismatch. */
const MISSING_SIGNATURE_400 = apiError(
  400,
  "400 messages.1.content.0.thinking.signature: Field required",
);

function scripted<T>(results: readonly T[]): { attempt: () => Promise<T>; returned: T[] } {
  const returned: T[] = [];
  return {
    returned,
    attempt: async () => {
      const result = results[returned.length] as T;
      returned.push(result);
      return result;
    },
  };
}

const positive = (result: number) => result > 0;

describe("firstConclusive", () => {
  it("does not repeat a conclusive first attempt", async () => {
    const { attempt, returned } = scripted([1, 2, 3]);

    expect(await firstConclusive(attempt, positive, 3)).toBe(1);
    expect(returned).toEqual([1]);
  });

  it("stops at the first conclusive attempt", async () => {
    const { attempt, returned } = scripted([0, 0, 7, 8]);

    expect(await firstConclusive(attempt, positive, 4)).toBe(7);
    expect(returned).toEqual([0, 0, 7]);
  });

  it("gives up after the limit and returns the last result", async () => {
    const { attempt, returned } = scripted([0, -1, -2, 5]);

    expect(await firstConclusive(attempt, positive, 3)).toBe(-2);
    expect(returned).toEqual([0, -1, -2]);
  });

  it("runs a single attempt once", async () => {
    const { attempt, returned } = scripted([0, 5]);

    expect(await firstConclusive(attempt, positive, 1)).toBe(0);
    expect(returned).toEqual([0]);
  });

  it("does not retry an error from an attempt", async () => {
    let calls = 0;
    const attempt = async (): Promise<number> => {
      calls++;
      throw new Error("wrong tool sequence");
    };

    await expect(firstConclusive(attempt, positive, 3)).rejects.toThrow("wrong tool sequence");
    expect(calls).toBe(1);
  });

  it("does not retry an error from the check", async () => {
    const { attempt, returned } = scripted([0, 1]);
    const conclusive = (): boolean => {
      throw new Error("bad check");
    };

    await expect(firstConclusive(attempt, conclusive, 3)).rejects.toThrow("bad check");
    expect(returned).toEqual([0]);
  });

  it("refuses fewer than one attempt", async () => {
    const { attempt, returned } = scripted([1]);

    await expect(firstConclusive(attempt, positive, 0)).rejects.toThrow("at least 1");
    expect(returned).toEqual([]);
  });

  it("is given more than one attempt by the step-change tests", () => {
    expect(STEP_CHANGE_ATTEMPTS).toBeGreaterThan(1);
  });
});

describe("isSignature400", () => {
  it("accepts the thinking-signature 400", () => {
    expect(isSignature400(SIGNATURE_400)).toBe(true);
  });

  it("accepts it as the cause of another error", () => {
    expect(isSignature400(new Error("model call failed", { cause: SIGNATURE_400 }))).toBe(true);
  });

  it("rejects a 400 about something else", () => {
    expect(isSignature400(apiError(400, "max_tokens: must be greater than thinking"))).toBe(false);
  });

  it("rejects a 400 about a thinking signature that is not the binding mismatch", () => {
    expect(isSignature400(MISSING_SIGNATURE_400)).toBe(false);
    expect(isSignature400(apiError(400, "Invalid `signature` in `thinking` block"))).toBe(false);
  });

  it("rejects the same words with another status or without one", () => {
    expect(isSignature400(apiError(500, "Invalid `signature` in `thinking` block"))).toBe(false);
    expect(isSignature400(new Error("Invalid `signature` in `thinking` block"))).toBe(false);
  });

  it("rejects values that are not errors", () => {
    expect(isSignature400(undefined)).toBe(false);
    expect(isSignature400("signature thinking 400")).toBe(false);
  });

  it("stops on a cause cycle", () => {
    const error = apiError(500, "loop") as Error & { cause?: unknown };
    error.cause = error;

    expect(isSignature400(error)).toBe(false);
  });
});

type Shape = keyof typeof THINKING;

function transferReply(shape: Shape, thought: boolean): AIMessage {
  const content: Record<string, unknown>[] = [{ type: "text", text: "Transferring you." }];
  if (thought) {
    content.unshift({ ...THINKING[shape] });
  }
  return new AIMessage({
    content: content as never,
    tool_calls: [{ name: TRANSFER, args: {}, id: "call_transfer", type: "tool_call" }],
  });
}

function billingReply(shape: Shape): AIMessage {
  return new AIMessage({
    content: [
      { ...THINKING[shape], signature: "sig-b" },
      { type: "text", text: "Refunding." },
    ] as never,
    tool_calls: [
      { name: "issue_refund", args: { orderId: 42 }, id: "call_refund", type: "tool_call" },
    ],
  });
}

/** Triage's request, then `billingTurns` billing requests, each one longer. */
function requests(shape: Shape, thought: boolean, billingTurns: number): BaseMessage[][] {
  let history: BaseMessage[] = [
    REQUEST,
    transferReply(shape, thought),
    new ToolMessage({ content: "Transferred to billing.", tool_call_id: "call_transfer" }),
  ];
  const sent: BaseMessage[][] = [[new SystemMessage(TRIAGE), REQUEST]];
  for (let i = 0; i < billingTurns; i++) {
    sent.push([new SystemMessage(BILLING), ...history]);
    history = [
      ...history,
      billingReply(shape),
      new ToolMessage({ content: "Refunded 20 on order 42.", tool_call_id: "call_refund" }),
    ];
  }
  return sent;
}

function classify(sent: BaseMessage[][], error?: unknown): StepChange {
  return classifyStepChange(sent, error, OPTIONS);
}

describe.each(["v0", "v1"] as const)("classifyStepChange with %s thinking", (shape) => {
  it("finds the thinking blocks in the requests", () => {
    expect(thinkingBlocks(requests(shape, true, 1).at(-1) ?? [])).toHaveLength(1);
  });

  it("calls billing's own later thinking, without thinking on the transfer, inconclusive", () => {
    const sent = requests(shape, false, 2);
    expect(thinkingBlocks(sent.at(-1) ?? [])).toHaveLength(1);

    expect(classify(sent)).toBe("inconclusive");
  });

  it("calls the 400 on the first billing request reproduced", () => {
    expect(classify(requests(shape, true, 1), SIGNATURE_400)).toBe("reproduced");
  });

  it("calls the first billing request accepted with triage's thinking not reproduced", () => {
    expect(classify(requests(shape, true, 2))).toBe("not reproduced");
  });

  it("calls the 400 on a later billing request not reproduced", () => {
    // The first billing request, with triage's thinking, was accepted; only it counts.
    expect(classify(requests(shape, true, 2), SIGNATURE_400)).toBe("not reproduced");
  });

  it("calls the 400 without thinking on the transfer inconclusive", () => {
    expect(classify(requests(shape, false, 1), SIGNATURE_400)).toBe("inconclusive");
  });

  it("calls a 400 about something else another error", () => {
    const error = apiError(400, "max_tokens: must be greater than thinking budget");

    expect(classify(requests(shape, true, 1), error)).toBe("other error");
  });

  it("calls a missing-signature 400 on the first billing request another error", () => {
    expect(classify(requests(shape, true, 1), MISSING_SIGNATURE_400)).toBe("other error");
  });

  it("calls any other error another error", () => {
    expect(classify(requests(shape, true, 1), new Error("signature thinking"))).toBe("other error");
  });

  it("calls a run with no billing request inconclusive", () => {
    expect(classify(requests(shape, true, 0))).toBe("inconclusive");
  });
});

// `runStepChange` with scripted runs: each records the requests a real run would have sent,
// then returns the final messages or throws what the API would have thrown.

type Run = (recorder: RequestRecorder) => Promise<readonly BaseMessage[]>;

const answeredWithoutTransfer: Run = async (recorder) => {
  recorder.requests.push([new SystemMessage(TRIAGE), REQUEST]);
  return [REQUEST, new AIMessage("Please contact your bank.")];
};

function transferred(thought: boolean, error?: Error): Run {
  return async (recorder) => {
    const sent = requests("v0", thought, error === undefined ? 2 : 1);
    recorder.requests.push(...sent);
    if (error !== undefined) {
      throw error;
    }
    return (sent.at(-1) ?? []).slice(1);
  };
}

function scriptedRuns(runs: readonly Run[]): {
  attempt: () => Promise<StepChangeRun>;
  calls: number[];
} {
  const calls: number[] = [];
  return {
    calls,
    attempt: () => {
      const run = runs[calls.length] as Run;
      calls.push(1);
      return runStepChange(run, OPTIONS);
    },
  };
}

const conclusive = (run: StepChangeRun) => run.outcome !== "inconclusive";

describe("runStepChange", () => {
  it("fails at once on a missing transfer and does not retry it", async () => {
    // A later run with the 400 must not mask a run in which triage never transferred.
    const { attempt, calls } = scriptedRuns([
      answeredWithoutTransfer,
      transferred(true, SIGNATURE_400),
    ]);

    await expect(firstConclusive(attempt, conclusive, 3)).rejects.toThrow(
      `called ${TRANSFER} 0 times`,
    );
    expect(calls).toHaveLength(1);
  });

  it("retries a run without thinking until one reproduces the 400", async () => {
    const { attempt, calls } = scriptedRuns([transferred(false), transferred(true, SIGNATURE_400)]);

    const { outcome, error } = await firstConclusive(attempt, conclusive, 3);

    expect(outcome).toBe("reproduced");
    expect(error).toBe(SIGNATURE_400);
    expect(calls).toHaveLength(2);
  });

  it("does not retry an accepted run with thinking, which is not reproduced", async () => {
    const { attempt, calls } = scriptedRuns([transferred(true), transferred(true, SIGNATURE_400)]);

    const { outcome, error } = await firstConclusive(attempt, conclusive, 3);

    expect(outcome).toBe("not reproduced");
    expect(error).toBeUndefined();
    expect(calls).toHaveLength(1);
  });
});

describe("toolCalls", () => {
  it("names the agent whose reply made each call", () => {
    const reply = new AIMessage({
      content: "",
      name: "billing",
      tool_calls: [{ name: "issue_refund", args: { orderId: 42 }, id: "c1", type: "tool_call" }],
    });

    expect(toolCalls([REQUEST, reply])).toEqual([
      { name: "issue_refund", id: "c1", args: { orderId: 42 }, agent: "billing" },
    ]);
  });
});

describe("RequestRecorder", () => {
  it("records each request and finds them by system prompt", async () => {
    const recorder = new RequestRecorder();
    const triage = [new SystemMessage(TRIAGE), REQUEST];
    const billing = [new SystemMessage(BILLING), REQUEST];

    await recorder.handleChatModelStart({} as never, [triage, billing]);
    triage.push(new HumanMessage("later"));

    expect(recorder.requests).toHaveLength(2);
    expect(recorder.requests[0]).toHaveLength(2);
    expect(recorder.withSystemPrefix("You are the billing")).toEqual([billing]);
    expect(recorder.withSystemPrefix("You are the")).toHaveLength(2);
  });
});
