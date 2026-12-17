/**
 * Paid tests: the single-agent handoff pattern on Claude Haiku 5.5, under `outputVersion`
 * `"v0"` and `"v1"`.
 *
 * One `createAgent` agent whose step-config middleware swaps the system prompt and tools when
 * `currentStep` changes. The triage step thinks and transfers; the next model call has the
 * billing step's prompt and tools, with triage's thinking block still in the history.
 *
 * Without `stripThinkingMiddleware`, the API is expected to reject that call with the
 * thinking-signature 400. That 400 is why the README says the single-agent pattern is exposed
 * too, and why `stripThinkingMiddleware` exists. With it, the run completes.
 *
 * They are skipped unless the gate in `./gate.ts` allows them, which it never does in CI.
 */
import process from "node:process";

import {
  AIMessage,
  type BaseMessage,
  HumanMessage,
  SystemMessage,
  ToolMessage,
} from "@langchain/core/messages";
import { Command } from "@langchain/langgraph";
import { type AgentMiddleware, createAgent, createMiddleware, tool } from "langchain";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import { MODEL } from "../../examples/handoffGraph.js";
import { stripThinkingMiddleware } from "../../src/index.js";
import { liveEnabled, liveSuiteTitle } from "./gate.js";
import {
  firstConclusive,
  LIVE_TIMEOUT_MS,
  OUTPUT_VERSIONS,
  type OutputVersion,
  RequestRecorder,
  runStepChange,
  STEP_CHANGE_ATTEMPTS,
  type StepChangeRun,
  thinkingBlocks,
  thinkingModel,
  toolCallNames,
} from "./support.js";

// Haiku 5.5 decides on each turn whether to think. On a short, obvious request it mostly
// doesn't, and a run without triage's thinking shows nothing, so the prompt asks for reasoning
// and the request takes some to route.
const TRIAGE_PROMPT =
  "You are the triage step of a support team. Before you route a request, think through what " +
  "the customer is asking and which step should handle it. When the customer's request is " +
  "about a charge or a refund, call transfer_to_billing.";
const BILLING_PROMPT =
  "You are the billing step of a support team. Refund duplicate charges with issue_refund.";
const REQUEST =
  "My card statement shows two charges of 20 for order 42, one on Monday and one on Tuesday, " +
  "but I placed that order only once. Please refund the duplicate charge of 20.";
const TRANSFER = "transfer_to_billing";

const NOT_REPRODUCED =
  "STEP-CHANGE 400 DID NOT REPRODUCE: a thinking block from the triage step was sent to the " +
  "model after the step change swapped the system prompt and tools, and the API accepted it. " +
  "The README says the single-agent handoff pattern hits the thinking-signature 400, and that " +
  "is the reason stripThinkingMiddleware exists. Do not release on this claim as it stands: " +
  "report this result (model, output version, date, @langchain/anthropic version) so the " +
  "motivation for stripThinkingMiddleware and the README's wording can be revisited.";
const INCONCLUSIVE =
  `INCONCLUSIVE: in all ${STEP_CHANGE_ATTEMPTS} runs, triage's transfer carried no thinking ` +
  "block (the model did not think before transferring), so no run could show whether " +
  "thinking crossing the step change gets the 400. Rerun the test.";

const transferToBilling = tool(
  (_input, runtime) =>
    new Command({
      update: {
        currentStep: "billing",
        messages: [
          new ToolMessage({
            content: "Transferred to billing.",
            tool_call_id: runtime.toolCall?.id ?? "",
          }),
        ],
      },
    }),
  {
    name: TRANSFER,
    description: "Transfer the customer to the billing step, which handles charges and refunds.",
    schema: z.object({}),
  },
);

const issueRefund = tool(({ orderId, amount }) => `Refunded ${amount} on order ${orderId}.`, {
  name: "issue_refund",
  description: "Refund `amount` on the order `orderId`.",
  schema: z.object({ orderId: z.number().int(), amount: z.number() }),
});

const STEPS = {
  triage: { prompt: TRIAGE_PROMPT, tools: [TRANSFER] },
  billing: { prompt: BILLING_PROMPT, tools: ["issue_refund"] },
} as const;

/** Swap the system prompt and tools according to `currentStep`. */
const stepConfigMiddleware = createMiddleware({
  name: "StepConfig",
  stateSchema: z.object({ currentStep: z.enum(["triage", "billing"]).default("triage") }),
  wrapModelCall: (request, handler) => {
    const step = STEPS[request.state.currentStep ?? "triage"];
    const allowed: readonly string[] = step.tools;
    return handler({
      ...request,
      systemMessage: new SystemMessage(step.prompt),
      tools: request.tools.filter((t) => typeof t.name === "string" && allowed.includes(t.name)),
    });
  },
});

interface RunResult {
  readonly messages: BaseMessage[];
  readonly currentStep: unknown;
}

async function run(
  outputVersion: OutputVersion,
  strip: boolean,
  recorder: RequestRecorder,
): Promise<RunResult> {
  const middleware: AgentMiddleware[] = [stepConfigMiddleware];
  if (strip) {
    middleware.push(stripThinkingMiddleware());
  }
  const agent = createAgent({
    model: await thinkingModel(outputVersion),
    tools: [transferToBilling, issueRefund],
    middleware,
  });
  const result = await agent.invoke(
    { messages: [new HumanMessage(REQUEST)] },
    { callbacks: [recorder] },
  );
  const values = result as unknown as { messages: BaseMessage[]; currentStep?: unknown };
  return { messages: values.messages, currentStep: values.currentStep };
}

/** One run with `stripThinkingMiddleware`: triage's transfer and the recorded requests. */
async function runWithStrip(
  outputVersion: OutputVersion,
): Promise<{ transfer: AIMessage; recorder: RequestRecorder }> {
  const recorder = new RequestRecorder();

  const result = await run(outputVersion, true, recorder); // A 400 throws here.

  expect(result.currentStep).toBe("billing");
  const names = toolCallNames(result.messages);
  expect(names.filter((n) => n === TRANSFER)).toHaveLength(1);
  expect(names).toContain("issue_refund");
  const [transfer] = result.messages.filter((m) => toolCallNames([m]).includes(TRANSFER));
  expect(transfer !== undefined && AIMessage.isInstance(transfer)).toBe(true);
  return { transfer: transfer as AIMessage, recorder };
}

describe.skipIf(!liveEnabled(process.env))(
  liveSuiteTitle(`paid: single-agent step change on ${MODEL}`, process.env),
  { timeout: LIVE_TIMEOUT_MS },
  () => {
    describe.each(OUTPUT_VERSIONS)("outputVersion %s", (outputVersion) => {
      it("without stripThinkingMiddleware, the step change gets the 400", async () => {
        // Only an inconclusive run (triage didn't think before transferring) is repeated; the
        // first conclusive one decides. `tests/liveSupport.test.ts` covers the classification.
        const { outcome, error }: StepChangeRun = await firstConclusive(
          () =>
            runStepChange(
              async (recorder) => (await run(outputVersion, false, recorder)).messages,
              {
                stepPrompt: BILLING_PROMPT,
                transferTool: TRANSFER,
              },
            ),
          (result) => result.outcome !== "inconclusive",
          STEP_CHANGE_ATTEMPTS,
        );

        if (outcome === "other error") {
          throw error;
        }
        expect(outcome, INCONCLUSIVE).not.toBe("inconclusive");
        expect(outcome, NOT_REPRODUCED).not.toBe("not reproduced");
        expect(outcome).toBe("reproduced");
      });

      it("with stripThinkingMiddleware, the step change has no 400", async () => {
        const { transfer, recorder } = await firstConclusive(
          () => runWithStrip(outputVersion),
          (result) => thinkingBlocks([result.transfer]).length > 0,
          STEP_CHANGE_ATTEMPTS,
        );

        // Triage thought before transferring, and state keeps that thinking; no request after
        // the step change carried any.
        expect(thinkingBlocks([transfer]).length, INCONCLUSIVE).toBeGreaterThan(0);
        const afterStepChange = recorder.withSystemPrefix(BILLING_PROMPT);
        expect(afterStepChange.length).toBeGreaterThan(0);
        for (const request of afterStepChange) {
          expect(thinkingBlocks(request)).toEqual([]);
        }
      });
    });
  },
);
