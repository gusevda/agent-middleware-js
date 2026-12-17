import {
  AIMessage,
  type AIMessageFields,
  type BaseMessage,
  HumanMessage,
  SystemMessage,
  ToolMessage,
} from "@langchain/core/messages";
import { Command, MemorySaver } from "@langchain/langgraph";
import { type AgentMiddleware, createAgent, createMiddleware, tool } from "langchain";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import { stripThinking, stripThinkingMiddleware } from "../src/index.js";
import { type RecordedCall, RecordingChatModel } from "./fakes.js";

const TEXT = { type: "text", text: "Transferring you." };

/** The thinking shapes of both output versions, each paired with a step change. */
const THINKING_SHAPES = {
  v0: [
    { type: "thinking", thinking: "Order found, move on.", signature: "sig-a" },
    { type: "redacted_thinking", data: "opaque-a" },
  ],
  v1: [
    { type: "reasoning", reasoning: "Order found, move on.", signature: "sig-a" },
    { type: "non_standard", value: { type: "redacted_thinking", data: "opaque-a" } },
  ],
} as const;

const PROMPTS = {
  collect: "Collect the order number.",
  confirm: "Confirm the refund.",
} as const;

const STEP_TOOLS = {
  collect: ["advance"],
  confirm: ["refund"],
} as const;

type Step = keyof typeof PROMPTS;

const advance = tool(
  (_input, runtime) =>
    new Command({
      update: {
        step: "confirm",
        messages: [
          new ToolMessage({
            content: "Moved to confirm.",
            tool_call_id: runtime.toolCall?.id ?? "",
          }),
        ],
      },
    }),
  { name: "advance", description: "Move to the confirm step.", schema: z.object({}) },
);

const refund = tool(() => "Refunded.", {
  name: "refund",
  description: "Refund the order.",
  schema: z.object({}),
});

/**
 * A single-agent step config: swaps the system message and the tools by the `step` state
 * variable, as an app that changes an agent's instructions mid-conversation would.
 */
const stepConfigMiddleware = createMiddleware({
  name: "StepConfig",
  stateSchema: z.object({ step: z.enum(["collect", "confirm"]).default("collect") }),
  wrapModelCall: (request, handler) => {
    const step: Step = request.state.step ?? "collect";
    const allowed: readonly string[] = STEP_TOOLS[step];
    return handler({
      ...request,
      systemMessage: new SystemMessage(PROMPTS[step]),
      tools: request.tools.filter((t) => typeof t.name === "string" && allowed.includes(t.name)),
    });
  },
});

function hasThinking(messages: readonly BaseMessage[]): boolean {
  return stripThinking(messages).some((message, i) => message !== messages[i]);
}

function scriptedResponses(shape: keyof typeof THINKING_SHAPES): AIMessageFields[] {
  const thinking = THINKING_SHAPES[shape];
  return [
    {
      content: [...thinking, TEXT, { type: "tool_use", id: "call_1", name: "advance", input: {} }],
      tool_calls: [{ name: "advance", args: {}, id: "call_1", type: "tool_call" }],
    },
    { content: [...thinking, { type: "text", text: "Your refund is confirmed." }] },
  ];
}

type Mode = "invoke" | "stream-values" | "stream-messages" | "streamEvents-v2";
const MODES: readonly Mode[] = ["invoke", "stream-values", "stream-messages", "streamEvents-v2"];

interface Run {
  readonly calls: readonly RecordedCall[];
  readonly stateMessages: BaseMessage[];
  readonly step: unknown;
}

async function runStepChange(
  mode: Mode,
  shape: keyof typeof THINKING_SHAPES,
  middleware: readonly AgentMiddleware[],
): Promise<Run> {
  const model = new RecordingChatModel(scriptedResponses(shape));
  const agent = createAgent({
    model,
    tools: [advance, refund],
    middleware: [stepConfigMiddleware, ...middleware] as const,
    checkpointer: new MemorySaver(),
  });
  const config = { configurable: { thread_id: `${mode}-${shape}` } };
  const input = { messages: [new HumanMessage("Refund order 42, please.")] };

  switch (mode) {
    case "invoke":
      await agent.invoke(input, config);
      break;
    case "stream-values":
    case "stream-messages": {
      const streamMode = mode === "stream-values" ? "values" : "messages";
      const chunks: unknown[] = [];
      for await (const chunk of await agent.stream(input, { ...config, streamMode })) {
        chunks.push(chunk);
      }
      expect(chunks.length).toBeGreaterThan(0);
      break;
    }
    case "streamEvents-v2": {
      const events: string[] = [];
      for await (const event of agent.streamEvents(input, { ...config, version: "v2" })) {
        events.push(event.event);
      }
      expect(events).toContain("on_chat_model_end");
      break;
    }
  }

  const snapshot = await agent.graph.getState(config);
  const values = snapshot.values as { messages: BaseMessage[]; step?: unknown };
  return { calls: model.calls, stateMessages: values.messages, step: values.step };
}

describe("stripThinkingMiddleware", () => {
  it("has a stable name", () => {
    expect(stripThinkingMiddleware().name).toBe("StripThinkingMiddleware");
    expect(stripThinkingMiddleware().name).toBe(stripThinkingMiddleware().name);
  });

  it("passes stripped messages to the handler and returns its result untouched", async () => {
    const middleware = stripThinkingMiddleware();
    const thinking = { type: "thinking", thinking: "Hand off.", signature: "sig" };
    const original = new AIMessage({ content: [thinking, TEXT] });
    const messages: BaseMessage[] = [new HumanMessage("refund please"), original];
    const state = { messages: [...messages] };
    const stateBefore = state.messages.map((m) => m.toDict());
    const response = new AIMessage("ok");
    const seen: { messages: BaseMessage[] }[] = [];

    const request = { messages, state, systemMessage: new SystemMessage("") };
    const handler = async (req: { messages: BaseMessage[] }) => {
      seen.push(req);
      return response;
    };
    const wrap = middleware.wrapModelCall as unknown as (
      req: typeof request,
      next: typeof handler,
    ) => Promise<unknown>;

    const result = await wrap(request, handler);

    expect(result).toBe(response);
    expect(seen).toHaveLength(1);
    expect(seen[0]?.messages[1]?.content).toEqual([TEXT]);
    expect(request.messages[1]).toBe(original);
    expect(original.content).toEqual([thinking, TEXT]);
    expect(state.messages.map((m) => m.toDict())).toEqual(stateBefore);
  });

  it("lets an error thrown inside the handler reach the caller unchanged", async () => {
    const middleware = stripThinkingMiddleware();
    const error = new Error("model call failed");
    const request = { messages: [new HumanMessage("hi")], state: { messages: [] } };
    const handler = async () => {
      throw error;
    };
    const wrap = middleware.wrapModelCall as unknown as (
      req: typeof request,
      next: typeof handler,
    ) => Promise<unknown>;

    await expect(wrap(request, handler)).rejects.toBe(error);
  });

  it("lets a model error inside createAgent reach the caller unchanged", async () => {
    const error = new Error("model call failed");
    const model = new RecordingChatModel([error]);
    const agent = createAgent({ model, tools: [], middleware: [stripThinkingMiddleware()] });

    await expect(agent.invoke({ messages: [new HumanMessage("hi")] })).rejects.toBe(error);
  });

  describe.each(Object.keys(THINKING_SHAPES) as (keyof typeof THINKING_SHAPES)[])(
    "after a step change (%s blocks)",
    (shape) => {
      it.each(MODES)("sends no thinking block to the model under %s", async (mode) => {
        const { calls, stateMessages, step } = await runStepChange(mode, shape, [
          stripThinkingMiddleware(),
        ]);

        expect(step).toBe("confirm");
        const toolMessage = stateMessages.find((m) => ToolMessage.isInstance(m));
        expect((toolMessage as ToolMessage | undefined)?.tool_call_id).toBe("call_1");
        expect(calls).toHaveLength(2);
        const [first, second] = calls;
        expect(first?.systemMessage?.text).toBe(PROMPTS.collect);
        expect(first?.toolNames).toEqual(["advance"]);
        expect(second?.systemMessage?.text).toBe(PROMPTS.confirm);
        expect(second?.toolNames).toEqual(["refund"]);
        expect(hasThinking(second?.conversation ?? [])).toBe(false);
        // The earlier reply reaches the model without its thinking blocks, text and tool use kept.
        const earlierReply = second?.conversation.find((m) => AIMessage.isInstance(m));
        expect(earlierReply?.content).toEqual([
          TEXT,
          { type: "tool_use", id: "call_1", name: "advance", input: {} },
        ]);

        // Agent state still holds both replies with their thinking blocks.
        const replies = stateMessages.filter((m) => AIMessage.isInstance(m));
        expect(replies).toHaveLength(2);
        for (const reply of replies) {
          expect(hasThinking([reply])).toBe(true);
          expect(reply.content).toEqual(expect.arrayContaining([...THINKING_SHAPES[shape]]));
        }
      });
    },
  );

  it("is what keeps thinking away from the model (control run without it)", async () => {
    const { calls } = await runStepChange("invoke", "v0", []);

    expect(calls).toHaveLength(2);
    expect(hasThinking(calls[1]?.conversation ?? [])).toBe(true);
  });
});
