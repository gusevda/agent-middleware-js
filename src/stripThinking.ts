import { AIMessage, type AIMessageFields, type BaseMessage } from "@langchain/core/messages";

import { isThinkingBlock } from "./blocks.js";

function withContent(message: AIMessage, content: AIMessage["content"]): AIMessage {
  const fields: AIMessageFields = {
    content,
    additional_kwargs: message.additional_kwargs,
    response_metadata: message.response_metadata,
    tool_calls: message.tool_calls ?? [],
    invalid_tool_calls: message.invalid_tool_calls ?? [],
  };
  if (message.id !== undefined) {
    fields.id = message.id;
  }
  if (message.name !== undefined) {
    fields.name = message.name;
  }
  if (message.usage_metadata !== undefined) {
    fields.usage_metadata = message.usage_metadata;
  }
  return new AIMessage(fields);
}

/**
 * Return the messages with every thinking block removed.
 *
 * Thinking blocks are `thinking`, `redacted_thinking` and LangChain's standard `reasoning`
 * block, plus `non_standard` blocks whose `value.type` is `thinking` or `redacted_thinking`
 * (how `@langchain/core` stores Anthropic redacted thinking under `outputVersion: "v1"`).
 * Other `non_standard` blocks are kept.
 *
 * Only `AIMessage`s with array content are changed. Each changed message is a new `AIMessage`;
 * the input array, its messages and their content arrays are never mutated. Messages without
 * thinking blocks are returned as the same instances.
 */
export function stripThinking(messages: readonly BaseMessage[]): BaseMessage[] {
  return messages.map((message) => {
    if (!AIMessage.isInstance(message) || !Array.isArray(message.content)) {
      return message;
    }
    const blocks = message.content;
    const kept = blocks.filter((block) => !isThinkingBlock(block));
    return kept.length === blocks.length ? message : withContent(message, kept);
  });
}
