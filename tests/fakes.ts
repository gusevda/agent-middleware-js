import type { CallbackManagerForLLMRun } from "@langchain/core/callbacks/manager";
import {
  BaseChatModel,
  type BaseChatModelParams,
  type BindToolsInput,
} from "@langchain/core/language_models/chat_models";
import {
  AIMessage,
  type AIMessageFields,
  type BaseMessage,
  SystemMessage,
} from "@langchain/core/messages";
import type { ChatResult } from "@langchain/core/outputs";

/** What the model received on one call. */
export interface RecordedCall {
  /** Every message passed to the model, system message included. */
  readonly messages: BaseMessage[];
  /** The system message, if the first message was one. */
  readonly systemMessage: SystemMessage | undefined;
  /** The messages after the system message. */
  readonly conversation: BaseMessage[];
  /** The names of the tools bound for this call. */
  readonly toolNames: string[];
}

/** A scripted reply, or an error the model call throws. */
export type ScriptedResponse = AIMessageFields | Error;

interface Script {
  readonly responses: readonly ScriptedResponse[];
  next: number;
  readonly calls: RecordedCall[];
}

function toolName(tool: BindToolsInput): string {
  if (typeof tool === "object" && tool !== null) {
    if ("name" in tool && typeof tool.name === "string") {
      return tool.name;
    }
    if ("function" in tool && typeof tool.function?.name === "string") {
      return tool.function.name;
    }
  }
  return "<unknown>";
}

/**
 * A scripted fake chat model that records every message list, system message and tool set it
 * receives. Each call returns a new `AIMessage` built from the next scripted response, or
 * throws it when it is an `Error`.
 *
 * `bindTools` returns a new instance that shares the script and the recorded calls, so
 * `createAgent` can bind a different tool set on every model call.
 */
export class RecordingChatModel extends BaseChatModel {
  readonly #script: Script;
  readonly #toolNames: string[];

  constructor(
    responses: readonly ScriptedResponse[],
    fields: BaseChatModelParams = {},
    shared?: { script: Script; toolNames: string[] },
  ) {
    super(fields);
    this.#script = shared?.script ?? { responses, next: 0, calls: [] };
    this.#toolNames = shared?.toolNames ?? [];
  }

  /** Every call the model (or any instance bound from it) received, in order. */
  get calls(): readonly RecordedCall[] {
    return this.#script.calls;
  }

  _llmType(): string {
    return "recording-fake";
  }

  override bindTools(tools: BindToolsInput[]): RecordingChatModel {
    return new RecordingChatModel([], {}, { script: this.#script, toolNames: tools.map(toolName) });
  }

  async _generate(
    messages: BaseMessage[],
    _options: this["ParsedCallOptions"],
    _runManager?: CallbackManagerForLLMRun,
  ): Promise<ChatResult> {
    const [first, ...rest] = messages;
    const systemMessage =
      first !== undefined && SystemMessage.isInstance(first) ? first : undefined;
    this.#script.calls.push({
      messages: [...messages],
      systemMessage,
      conversation: systemMessage === undefined ? [...messages] : rest,
      toolNames: [...this.#toolNames],
    });
    const response = this.#script.responses[this.#script.next];
    if (response === undefined) {
      throw new Error(
        `RecordingChatModel ran out of scripted responses at call ${this.#script.next}`,
      );
    }
    this.#script.next += 1;
    if (response instanceof Error) {
      throw response;
    }
    const message = new AIMessage(structuredClone(response));
    return { generations: [{ message, text: message.text }] };
  }
}
