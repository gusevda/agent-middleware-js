import {
  AIMessage,
  AIMessageChunk,
  type BaseMessage,
  HumanMessage,
  ToolMessage,
} from "@langchain/core/messages";
import { describe, expect, it } from "vitest";

import { stripThinking } from "../src/index.js";

const THINKING = { type: "thinking", thinking: "The user wants a refund.", signature: "sig-a" };
const REDACTED = { type: "redacted_thinking", data: "opaque-data" };
const REASONING = { type: "reasoning", reasoning: "Check the order.", signature: "sig-r" };
const NON_STANDARD_REDACTED = {
  type: "non_standard",
  value: { type: "redacted_thinking", data: "opaque-data-v1" },
};
const NON_STANDARD_THINKING = {
  type: "non_standard",
  value: { type: "thinking", thinking: "Hmm.", signature: "sig-n" },
};
const NON_STANDARD_OTHER = { type: "non_standard", value: { type: "citation_marker", n: 1 } };
const TEXT = { type: "text", text: "Let me transfer you." };
const TOOL_USE = { type: "tool_use", id: "call_1", name: "transfer", input: {} };
const USAGE = { input_tokens: 3, output_tokens: 5, total_tokens: 8 };

function aiWithThinking(): AIMessage {
  const message = new AIMessage({
    content: [THINKING, REDACTED, TEXT, TOOL_USE],
    id: "ai-1",
    name: "triage",
    tool_calls: [{ name: "transfer", args: {}, id: "call_1", type: "tool_call" }],
    additional_kwargs: { extra: "kept" },
    response_metadata: { model_provider: "anthropic" },
  });
  // Core infers this property's type from the message structure, which resolves to
  // `undefined` for a plain `AIMessage`, so a real value needs a cast.
  message.usage_metadata = USAGE as unknown as AIMessage["usage_metadata"];
  return message;
}

function onlyMessage(messages: BaseMessage[]): BaseMessage {
  expect(messages).toHaveLength(1);
  const [message] = messages;
  if (message === undefined) {
    throw new Error("unreachable");
  }
  return message;
}

describe("stripThinking", () => {
  it("removes thinking and redacted_thinking blocks", () => {
    const result = onlyMessage(stripThinking([aiWithThinking()]));

    expect(AIMessage.isInstance(result)).toBe(true);
    expect(result.content).toEqual([TEXT, TOOL_USE]);
  });

  it("removes reasoning blocks", () => {
    const result = onlyMessage(stripThinking([new AIMessage({ content: [REASONING, TEXT] })]));

    expect(result.content).toEqual([TEXT]);
  });

  it("removes non_standard blocks wrapping thinking or redacted_thinking", () => {
    const message = new AIMessage({
      content: [NON_STANDARD_THINKING, TEXT, NON_STANDARD_REDACTED],
    });

    const result = onlyMessage(stripThinking([message]));

    expect(result.content).toEqual([TEXT]);
  });

  it("keeps other non_standard blocks", () => {
    const message = new AIMessage({ content: [NON_STANDARD_REDACTED, NON_STANDARD_OTHER, TEXT] });

    const result = onlyMessage(stripThinking([message]));

    expect(result.content).toEqual([NON_STANDARD_OTHER, TEXT]);
  });

  it("keeps non_standard blocks with a missing or odd value", () => {
    const odd = [
      { type: "non_standard" },
      { type: "non_standard", value: null },
      { type: "non_standard", value: "thinking" },
      { type: "non_standard", value: { type: ["thinking"] } },
    ];
    const message = new AIMessage({ content: [THINKING, ...odd] });

    const result = onlyMessage(stripThinking([message]));

    expect(result.content).toEqual(odd);
  });

  it("keeps blocks whose type is not a string", () => {
    const odd = { type: ["thinking"], data: "x" };
    const message = new AIMessage({
      content: [THINKING, odd, TEXT] as unknown as AIMessage["content"],
    });

    const result = onlyMessage(stripThinking([message]));

    expect(result.content).toEqual([odd, TEXT]);
  });

  it("keeps the other message fields", () => {
    const result = onlyMessage(stripThinking([aiWithThinking()]));

    expect(AIMessage.isInstance(result)).toBe(true);
    const ai = result as AIMessage;
    expect(ai.id).toBe("ai-1");
    expect(ai.name).toBe("triage");
    expect(ai.tool_calls).toEqual([
      { name: "transfer", args: {}, id: "call_1", type: "tool_call" },
    ]);
    expect(ai.additional_kwargs).toEqual({ extra: "kept" });
    expect(ai.response_metadata).toEqual({ model_provider: "anthropic" });
    expect(ai.usage_metadata).toEqual(USAGE);
  });

  it("does not mutate its input", () => {
    const message = aiWithThinking();
    const messages: BaseMessage[] = [new HumanMessage("refund please"), message];
    const before = structuredClone(messages.map((m) => m.toDict()));
    const originalContent = message.content;
    const originalBlocks = [...(originalContent as unknown[])];

    const result = stripThinking(messages);

    expect(messages.map((m) => m.toDict())).toEqual(before);
    expect(messages).toHaveLength(2);
    expect(messages[1]).toBe(message);
    expect(message.content).toBe(originalContent);
    expect(message.content).toEqual(originalBlocks);
    expect(result).not.toBe(messages);
    expect(result[1]).not.toBe(message);
    expect(result[1]?.content).not.toBe(originalContent);
  });

  it("strips every AI message", () => {
    const first = new AIMessage({ content: [THINKING, TEXT] });
    const second = new AIMessage({ content: [REDACTED, { type: "text", text: "Done." }] });

    const result = stripThinking([first, new HumanMessage("thanks"), second]);

    expect(result.map((m) => m.content)).toEqual([
      [TEXT],
      "thanks",
      [{ type: "text", text: "Done." }],
    ]);
  });

  it("strips AI message chunks", () => {
    const chunk = new AIMessageChunk({ content: [THINKING, TEXT], id: "chunk-1" });

    const result = onlyMessage(stripThinking([chunk]));

    expect(result.content).toEqual([TEXT]);
    expect(result.id).toBe("chunk-1");
  });

  it("returns messages without thinking as the same instances", () => {
    const messages: BaseMessage[] = [
      new HumanMessage("hi"),
      new AIMessage("plain text"),
      new AIMessage({ content: [TEXT] }),
      new ToolMessage({ content: "ok", tool_call_id: "call_1" }),
    ];

    const result = stripThinking(messages);

    expect(result).toHaveLength(messages.length);
    result.forEach((message, i) => {
      expect(message).toBe(messages[i]);
    });
  });

  it("only changes AI messages", () => {
    const human = new HumanMessage({ content: [THINKING, TEXT] });

    const result = onlyMessage(stripThinking([human]));

    expect(result).toBe(human);
    expect(result.content).toEqual([THINKING, TEXT]);
  });

  it("returns an empty array for an empty input", () => {
    expect(stripThinking([])).toEqual([]);
  });
});
