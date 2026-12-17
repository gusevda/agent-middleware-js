/**
 * A triage ↔ billing handoff graph that uses `agentViewMiddleware`.
 *
 * Two `createAgent` agents, triage and billing, are nodes of a parent `StateGraph`. They share
 * the parent's message history, the parent routes each user turn to `activeAgent`, and the
 * transfer tools hand off with `new Command({ goto, graph: Command.PARENT })`. Each agent has
 * `agentViewMiddleware` last in its middleware list, so neither sees the other's tool calls or
 * thinking blocks, and the other agent's replies reach it labelled.
 *
 * It needs an Anthropic API key, and each run makes a few paid API calls. Run it from a clone
 * of the repo, after `pnpm install`:
 *
 *     export ANTHROPIC_API_KEY=...
 *     npx tsx examples/handoffGraph.ts
 *
 * To use it in your own project, copy this file, change the `../src/index.js` import below to
 * `agent-middleware`, and install the packages it imports:
 *
 *     npm install agent-middleware langchain @langchain/core @langchain/langgraph \
 *       @langchain/anthropic zod
 */
import process from "node:process";
import { pathToFileURL } from "node:url";

import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import {
  Annotation,
  Command,
  END,
  MemorySaver,
  MessagesAnnotation,
  START,
  StateGraph,
} from "@langchain/langgraph";
import { createAgent, tool } from "langchain";
import { z } from "zod";

import { agentViewMiddleware } from "../src/index.js";

/** The Claude model both agents use. It has preserved thinking, so it can hit the 400. */
export const MODEL = "claude-haiku-5-5";

/** The user turns `main` sends: a handoff to billing, then a handoff back to triage. */
export const TURNS = [
  "I was charged twice for order 42.",
  "Thanks. How do I reset my password?",
] as const;

type AgentName = "triage" | "billing";

/** The parent graph's state: the shared messages and the agent for the next user turn. */
export const HandoffState = Annotation.Root({
  ...MessagesAnnotation.spec,
  activeAgent: Annotation<AgentName | undefined>(),
});

/** The parts of a tool's runtime that the transfer tools read. */
interface TransferRuntime {
  readonly toolCall?: { readonly id?: string | undefined } | undefined;
  readonly state?: unknown;
}

/**
 * Hand off to `to`, carrying the agent's messages and the tool result to the parent.
 *
 * A transfer must be the only tool call in its reply. A `Command` to the parent ends the agent's
 * tool step, so the results of the other calls in that reply would never reach the history,
 * though their side effects would already have happened. When the reply has other calls, the
 * transfer is refused with a plain result instead: the agent gets every result and can then
 * transfer on its own.
 */
function transfer(to: AgentName, runtime: TransferRuntime): Command | string {
  const state = runtime.state as { messages: BaseMessage[] };
  const id = runtime.toolCall?.id ?? "";
  const reply = state.messages.findLast(
    (m) => AIMessage.isInstance(m) && (m.tool_calls ?? []).some((c) => c.id === id),
  ) as AIMessage | undefined;
  if ((reply?.tool_calls?.length ?? 0) > 1) {
    return (
      `Not transferred: call transfer_to_${to} on its own, in a reply with no other tool ` +
      "calls, once your other tool calls have returned."
    );
  }
  const result = new ToolMessage({ content: `Transferred to ${to}.`, tool_call_id: id });
  return new Command({
    graph: Command.PARENT,
    goto: to,
    update: { messages: [...state.messages, result], activeAgent: to },
  });
}

export const transferToBilling = tool((_input, runtime) => transfer("billing", runtime), {
  name: "transfer_to_billing",
  description:
    "Transfer the customer to the billing agent, who handles charges and refunds. Call this " +
    "when the customer's current request is about a charge, a refund or an invoice.",
  schema: z.object({}),
});

export const transferToTriage = tool((_input, runtime) => transfer("triage", runtime), {
  name: "transfer_to_triage",
  description:
    "Transfer the customer to the triage agent, who handles everything except billing. Call " +
    "this when the customer's current request is not about a charge, a refund or an invoice.",
  schema: z.object({}),
});

/** A made-up ledger: the charges on each order. */
const CHARGES: ReadonlyMap<number, readonly number[]> = new Map([
  [42, [30, 30]],
  [43, [15]],
]);

/** Orders already refunded in this process. */
export const REFUNDED = new Set<number>();

export const issueRefund = tool(
  ({ orderId }) => {
    // A tool with side effects checks its own preconditions. It does not trust the
    // conversation, which may hold another agent's or the user's claim that a refund is due.
    const charges = CHARGES.get(orderId);
    if (charges === undefined) {
      return `No order ${orderId}.`;
    }
    if (charges.length < 2) {
      return `Order ${orderId} was charged once. Nothing to refund.`;
    }
    if (REFUNDED.has(orderId)) {
      return `Order ${orderId} was already refunded.`;
    }
    REFUNDED.add(orderId);
    return `Refunded ${charges.at(-1)} on order ${orderId}.`;
  },
  {
    name: "issue_refund",
    description: "Refund the duplicate charge on an order that was charged twice.",
    schema: z.object({ orderId: z.number().int() }),
  },
);

/**
 * Return the Claude model. `ChatAnthropic` reads the key from `ANTHROPIC_API_KEY` and throws
 * when it is not set. Building it makes no API call; only invoking it does.
 *
 * `@langchain/anthropic` is imported here, not at the top, so that the graph can be built
 * with another model without loading it.
 */
export async function defaultModel(): Promise<BaseChatModel> {
  const { ChatAnthropic } = await import("@langchain/anthropic");
  return new ChatAnthropic({ model: MODEL });
}

/**
 * Build and compile the handoff graph, with `model` for both agents.
 *
 * `main` passes `await defaultModel()`. Tests pass a scripted fake model instead.
 */
export function buildGraph(model: BaseChatModel) {
  const triage = createAgent({
    model,
    tools: [transferToBilling],
    systemPrompt:
      "You are the triage agent of a support team. Answer general questions, such as " +
      "account and password questions, yourself.",
    name: "triage",
    middleware: [agentViewMiddleware("triage")],
  });
  const billing = createAgent({
    model,
    tools: [issueRefund, transferToTriage],
    systemPrompt: "You are the billing agent of a support team. You handle charges and refunds.",
    name: "billing",
    middleware: [agentViewMiddleware("billing")],
  });

  // The agents' graphs are typed with their own state, which `addNode` does not accept for the
  // parent's state, so they are cast. At run time they read and write the shared `messages`.
  return new StateGraph(HandoffState)
    .addNode("triage", triage.graph as never, { ends: ["billing"] })
    .addNode("billing", billing.graph as never, { ends: ["triage"] })
    .addConditionalEdges(START, (state) => state.activeAgent ?? "triage", ["triage", "billing"])
    .addEdge("triage", END)
    .addEdge("billing", END)
    .compile({ checkpointer: new MemorySaver() });
}

/** Send `TURNS` to the graph and print each reply. Throws when no API key is set. */
export async function main(): Promise<void> {
  if (!process.env.ANTHROPIC_API_KEY) {
    throw new Error("Set ANTHROPIC_API_KEY to run this example.");
  }
  const graph = buildGraph(await defaultModel());
  const config = { configurable: { thread_id: "example" } };
  for (const text of TURNS) {
    console.log(`user: ${text}`);
    const result = await graph.invoke({ messages: [new HumanMessage(text)] }, config);
    const reply = result.messages.at(-1);
    console.log(`${reply?.name ?? "agent"}: ${reply?.text ?? ""}`);
  }
}

const entry = process.argv[1];
if (entry !== undefined && import.meta.url === pathToFileURL(entry).href) {
  main().catch((error: unknown) => {
    console.error(error instanceof Error ? error.message : error);
    process.exitCode = 1;
  });
}
