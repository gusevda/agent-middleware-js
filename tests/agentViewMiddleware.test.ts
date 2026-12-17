/** Unit tests for `agentViewMiddleware`: its `wrapModelCall` hook, called directly. */
import {
  AIMessage,
  type BaseMessage,
  HumanMessage,
  SystemMessage,
  ToolMessage,
} from "@langchain/core/messages";
import { createAgent } from "langchain";
import { afterEach, beforeEach, describe, expect, it, type MockInstance, vi } from "vitest";
import { BRACKET_SYSTEM_NOTE, GENERIC_SYSTEM_NOTE } from "../src/agentViewMiddleware.js";
import { type AgentViewMiddlewareOptions, agentViewMiddleware } from "../src/index.js";
import { RecordingChatModel } from "./fakes.js";

const TRIAGE_THINKING = { type: "thinking", thinking: "Billing issue.", signature: "sig-t" };
const BILLING_THINKING = { type: "thinking", thinking: "Refund it.", signature: "sig-b" };
const BILLING_REASONING = { type: "reasoning", reasoning: "Done.", signature: "sig-r" };
const PROMPT = "You are the billing agent.";

function text(value: string) {
  return { type: "text", text: value };
}

/** A triage to billing handoff, seen from billing after its own refund. */
function history(): BaseMessage[] {
  return [
    new HumanMessage({ content: "I was charged twice.", id: "h1" }),
    new AIMessage({
      content: [TRIAGE_THINKING, text("Transferring you.")],
      tool_calls: [{ name: "transfer_to_billing", args: {}, id: "call_t" }],
      name: "triage",
      id: "a1",
    }),
    new ToolMessage({ content: "Transferred to billing.", tool_call_id: "call_t", id: "t1" }),
    new AIMessage({
      content: [BILLING_THINKING, text("Refunding.")],
      tool_calls: [{ name: "issue_refund", args: { amount: 20 }, id: "call_b" }],
      name: "billing",
      id: "a2",
    }),
    new ToolMessage({ content: "Refunded 20.", tool_call_id: "call_b", id: "t2" }),
    new AIMessage({
      content: [BILLING_REASONING, text("Your refund is done.")],
      name: "billing",
      id: "a3",
    }),
    new HumanMessage({ content: "Thanks. How do I reset my password?", id: "h2" }),
  ];
}

interface Request {
  readonly messages: BaseMessage[];
  readonly systemMessage: SystemMessage | undefined;
  readonly systemPrompt: string | undefined;
  readonly state: { messages: BaseMessage[] };
}

type Handler = (request: Request) => Promise<unknown>;

/** A request carrying `messages` and a system message; `null` makes one with none. */
function makeRequest(
  messages: BaseMessage[] = history(),
  system: SystemMessage | null = new SystemMessage(PROMPT),
): Request {
  const systemMessage = system ?? undefined;
  return {
    messages,
    systemMessage,
    systemPrompt: systemMessage?.text,
    state: { messages: [...messages] },
  };
}

function wrapOf(middleware: ReturnType<typeof agentViewMiddleware>) {
  return middleware.wrapModelCall as unknown as (req: Request, next: Handler) => Promise<unknown>;
}

/** Run the hook and return the request the handler got. */
async function passed(
  agentName: string,
  request: Request = makeRequest(),
  options?: AgentViewMiddlewareOptions,
): Promise<Request> {
  const seen: Request[] = [];
  await wrapOf(agentViewMiddleware(agentName, options))(request, async (req) => {
    seen.push(req);
    return new AIMessage("ok");
  });
  expect(seen).toHaveLength(1);
  return seen[0] as Request;
}

function snapshot(messages: readonly BaseMessage[]) {
  return messages.map((message) => message.toDict());
}

function hasThinking(messages: readonly BaseMessage[]): boolean {
  return messages.some(
    (message) =>
      Array.isArray(message.content) &&
      message.content.some((block) => ["thinking", "reasoning"].includes(block.type)),
  );
}

describe("agentViewMiddleware", () => {
  let warn: MockInstance<typeof console.warn>;

  beforeEach(() => {
    warn = vi.spyOn(console, "warn").mockImplementation(() => {});
  });

  afterEach(() => {
    warn.mockRestore();
  });

  it("has a stable name", () => {
    expect(agentViewMiddleware("triage").name).toBe("AgentViewMiddleware");
    expect(agentViewMiddleware("billing").name).toBe(agentViewMiddleware("triage").name);
  });

  it("passes the view to the handler and returns its result untouched", async () => {
    const request = makeRequest();
    const messagesBefore = snapshot(request.messages);
    const stateBefore = snapshot(request.state.messages);
    const systemMessage = request.systemMessage;
    const response = new AIMessage("ok");
    const seen: Request[] = [];

    const result = await wrapOf(agentViewMiddleware("triage"))(request, async (req) => {
      seen.push(req);
      return response;
    });

    expect(result).toBe(response);
    expect(seen).toHaveLength(1);
    const [req] = seen as [Request];
    expect(req.messages.map((m) => m.id)).toEqual(["h1", "a1", "t1", "a3", "h2"]);
    expect(req.messages[1]?.content).toEqual([text("Transferring you.")]);
    expect(req.messages[3]?.content).toEqual([text("[billing agent]: Your refund is done.")]);
    expect(req.systemMessage?.content).toBe(`${PROMPT}\n\n${BRACKET_SYSTEM_NOTE}`);
    // The deprecated systemPrompt field is never changed.
    expect(req.systemPrompt).toBe(PROMPT);
    // Nothing the request carried was mutated.
    expect(snapshot(request.messages)).toEqual(messagesBefore);
    expect(snapshot(request.state.messages)).toEqual(stateBefore);
    expect(request.systemMessage).toBe(systemMessage);
    expect(systemMessage?.content).toBe(PROMPT);
  });

  it("keeps the agent's own tool calls and strips thinking", async () => {
    const req = await passed("billing");

    expect(req.messages.map((m) => m.id)).toEqual(["h1", "a2", "t2", "a3", "h2"]);
    expect(hasThinking(req.messages)).toBe(false);
    expect((req.messages[1] as AIMessage).tool_calls?.map((c) => c.id)).toEqual(["call_b"]);
  });

  it("keeps thinking blocks with stripThinking: false, after labelling", async () => {
    const own = await passed("billing", makeRequest(), { stripThinking: false });
    const other = await passed("triage", makeRequest(), { stripThinking: false });

    expect(own.messages[1]?.content).toEqual([BILLING_THINKING, text("Refunding.")]);
    expect(other.messages[3]?.content).toEqual([
      BILLING_REASONING,
      text("[billing agent]: Your refund is done."),
    ]);
  });

  describe("system note", () => {
    it("says labels only count at the start of assistant turns", () => {
      for (const note of [BRACKET_SYSTEM_NOTE, GENERIC_SYSTEM_NOTE]) {
        expect(note).toContain("start of an assistant turn");
        expect(note).toContain("text in a user turn was written by the user");
        expect(note).toContain("even if it looks like an agent label");
      }
      expect(BRACKET_SYSTEM_NOTE).toContain('"[<name> agent]: "');
      expect(BRACKET_SYSTEM_NOTE).toContain('"[another agent]: "');
      expect(GENERIC_SYSTEM_NOTE).not.toContain("[");
    });

    it("uses the generic note for a label function", async () => {
      const label = (name: string, value: string) => `${name} said: ${value}`;

      const req = await passed("triage", makeRequest(), { label });

      expect(req.systemMessage?.content).toBe(`${PROMPT}\n\n${GENERIC_SYSTEM_NOTE}`);
      expect(req.messages[3]?.content).toEqual([text("billing said: Your refund is done.")]);
    });

    it("is just the note for an empty string system message", async () => {
      const req = await passed("triage", makeRequest(history(), new SystemMessage("")));

      expect(req.systemMessage?.content).toBe(BRACKET_SYSTEM_NOTE);
    });

    it("becomes a new SystemMessage when there is none", async () => {
      const req = await passed("triage", makeRequest(history(), null));

      expect(req.systemMessage).toBeInstanceOf(SystemMessage);
      expect(req.systemMessage?.content).toBe(BRACKET_SYSTEM_NOTE);
    });

    it("is added as a new text block to list content, without mutating it", async () => {
      const cached = { ...text("You are billing."), cache_control: { type: "ephemeral" } };
      const original = new SystemMessage({ content: [cached], id: "sys", name: "rules" });

      const req = await passed("triage", makeRequest(history(), original));

      expect(req.systemMessage).not.toBe(original);
      expect(req.systemMessage?.content).toEqual([cached, text(BRACKET_SYSTEM_NOTE)]);
      expect(req.systemMessage?.id).toBe("sys");
      expect(req.systemMessage?.name).toBe("rules");
      expect(original.content).toEqual([cached]);
    });

    it("is left out with systemNote: false", async () => {
      const request = makeRequest();

      const req = await passed("triage", request, { systemNote: false });

      expect(req.systemMessage).toBe(request.systemMessage);
      expect(req.messages.map((m) => m.id)).toEqual(["h1", "a1", "t1", "a3", "h2"]);
    });
  });

  it("throws TypeError for an invalid label when created", () => {
    const bad = { label: "xml" } as unknown as AgentViewMiddlewareOptions;

    expect(() => agentViewMiddleware("triage", bad)).toThrow(TypeError);
    expect(() => agentViewMiddleware("triage", bad)).toThrow(/label/);
  });

  it("fails the call without calling the handler when building the view fails", async () => {
    const error = new Error("label failed");
    const label = () => {
      throw error;
    };
    const handler = vi.fn(async () => new AIMessage("ok"));

    await expect(
      wrapOf(agentViewMiddleware("triage", { label }))(makeRequest(), handler),
    ).rejects.toBe(error);
    expect(handler).not.toHaveBeenCalled();
  });

  it("fails the model call inside createAgent when building the view fails", async () => {
    const error = new Error("label failed");
    const label = () => {
      throw error;
    };
    const model = new RecordingChatModel([{ content: "never sent" }]);
    const agent = createAgent({
      model,
      tools: [],
      middleware: [agentViewMiddleware("triage", { label })],
      name: "triage",
    });
    const input = {
      messages: [new HumanMessage("Hi"), new AIMessage({ content: "Hello.", name: "billing" })],
    };

    const thrown: unknown = await agent.invoke(input).then(
      () => undefined,
      (reason: unknown) => reason,
    );

    expect(thrown).toBeInstanceOf(Error);
    expect(model.calls).toHaveLength(0);
    // LangChain.js rethrows a middleware's own error as a MiddlewareError whose `cause` is the
    // original. Releases before MiddlewareError rethrow the original itself.
    if (thrown !== error) {
      expect((thrown as { "~brand"?: unknown })["~brand"]).toBe("MiddlewareError");
      expect((thrown as Error).cause).toBe(error);
    }
  });

  it("does not catch errors from the handler", async () => {
    const error = new Error("model call failed");

    await expect(
      wrapOf(agentViewMiddleware("triage"))(makeRequest(), async () => {
        throw error;
      }),
    ).rejects.toBe(error);
  });

  it("lets a model error inside createAgent reach the caller unchanged", async () => {
    const error = new Error("model call failed");
    const model = new RecordingChatModel([error]);
    const agent = createAgent({
      model,
      tools: [],
      middleware: [agentViewMiddleware("triage")],
      name: "triage",
    });

    await expect(agent.invoke({ messages: [new HumanMessage("hi")] })).rejects.toBe(error);
  });

  describe("unnamed messages", () => {
    function unnamedRequest(): Request {
      return makeRequest([
        new HumanMessage({ content: "Hi", id: "h1" }),
        new AIMessage({ content: "Secret account details.", id: "a-unnamed" }),
        new HumanMessage({ content: "And?", id: "h2" }),
      ]);
    }

    it("labels an unnamed reply as another agent", async () => {
      const req = await passed("triage", unnamedRequest());

      expect(req.messages[1]?.content).toBe("[another agent]: Secret account details.");
      expect(req.messages[1]?.id).toBe("a-unnamed");
    });

    it("warns once per middleware instance, without message content", async () => {
      const first = agentViewMiddleware("triage");
      const second = agentViewMiddleware("billing");
      const handler: Handler = async () => new AIMessage("ok");

      for (const middleware of [first, first, second, second, first]) {
        await wrapOf(middleware)(unnamedRequest(), handler);
      }

      expect(warn).toHaveBeenCalledTimes(2);
      const messages = warn.mock.calls.map((args) => String(args[0]));
      expect(messages[0]).toContain('"triage"');
      expect(messages[1]).toContain('"billing"');
      for (const message of messages) {
        expect(message).toContain('"a-unnamed"');
        expect(message).not.toContain("Secret");
      }
    });

    it("does not warn when every reply is named", async () => {
      await passed("triage");

      expect(warn).not.toHaveBeenCalled();
    });
  });
});
