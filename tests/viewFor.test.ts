/**
 * Tests for `viewFor`, driven by language-neutral JSON fixtures.
 *
 * `fixtures/shared/agent_view` holds the Python package's fixtures, copied unchanged (see the
 * `SOURCE` file there). `fixtures/js/agent_view` holds the JS-only fixtures, in the same format:
 *
 * - `description`: what the fixture checks.
 * - `label`: `"bracket"`, or `{"callable": "<name>"}` naming a function from `CALLABLE_LABELS`.
 * - `history`: the shared message history.
 * - `views`: for each agent name, `view` (the expected agent view) and `warnings` (how many
 *   warnings one call emits after a reset).
 *
 * A message is an object with `type` (`human`, `ai`, `system` or `tool`), `id` and `content`,
 * plus `name`, `tool_calls` (`id`, `name`, `args`), `tool_call_id` and `additional_kwargs` where
 * they apply.
 */
import { readdirSync, readFileSync } from "node:fs";

import {
  AIMessage,
  type BaseMessage,
  HumanMessage,
  SystemMessage,
  ToolMessage,
} from "@langchain/core/messages";
import { afterEach, beforeEach, describe, expect, it, type MockInstance, vi } from "vitest";

import { type Label, stripThinking, viewFor } from "../src/index.js";
import { resetUnnamedWarning } from "../src/viewFor.js";

const SHARED_DIR = new URL("./fixtures/shared/agent_view/", import.meta.url);
const JS_DIR = new URL("./fixtures/js/agent_view/", import.meta.url);

const CALLABLE_LABELS: Record<string, (name: string, text: string) => string> = {
  said: (name, text) => `${name} said: ${text}`,
};

type MessageData = Record<string, unknown> & { type: string };

interface Fixture {
  readonly description: string;
  readonly label: "bracket" | { callable: string };
  readonly history: MessageData[];
  readonly views: Record<string, { warnings: number; view: MessageData[] }>;
}

function load(dir: URL, file: string): Fixture {
  return JSON.parse(readFileSync(new URL(file, dir), "utf8")) as Fixture;
}

function jsonFiles(dir: URL): string[] {
  return readdirSync(dir)
    .filter((file) => file.endsWith(".json"))
    .sort();
}

function toMessage(data: MessageData): BaseMessage {
  const { type, ...fields } = data;
  switch (type) {
    case "human":
      return new HumanMessage(fields as unknown as ConstructorParameters<typeof HumanMessage>[0]);
    case "ai":
      return new AIMessage(fields as unknown as ConstructorParameters<typeof AIMessage>[0]);
    case "system":
      return new SystemMessage(fields as unknown as ConstructorParameters<typeof SystemMessage>[0]);
    case "tool":
      return new ToolMessage(fields as unknown as ConstructorParameters<typeof ToolMessage>[0]);
    default:
      throw new Error(`unknown message type ${type}`);
  }
}

function toMessages(data: readonly MessageData[]): BaseMessage[] {
  return data.map(toMessage);
}

function labelOf(fixture: Fixture): Label {
  if (fixture.label === "bracket") {
    return "bracket";
  }
  const label = CALLABLE_LABELS[fixture.label.callable];
  if (label === undefined) {
    throw new Error(`unknown callable label ${fixture.label.callable}`);
  }
  return label;
}

/** The fields a message is compared by, like the Python messages' equality. */
function fieldsOf(message: BaseMessage): Record<string, unknown> {
  return {
    type: message.type,
    id: message.id,
    name: message.name,
    content: message.content,
    additional_kwargs: message.additional_kwargs,
    response_metadata: message.response_metadata,
    tool_calls: AIMessage.isInstance(message) ? message.tool_calls : undefined,
    invalid_tool_calls: AIMessage.isInstance(message) ? message.invalid_tool_calls : undefined,
    tool_call_id: ToolMessage.isInstance(message) ? message.tool_call_id : undefined,
  };
}

function cases(dir: URL): [string, string][] {
  return jsonFiles(dir).flatMap((file) =>
    Object.keys(load(dir, file).views).map((agent): [string, string] => [file, agent]),
  );
}

const FIXTURE_SETS = [
  ["shared", SHARED_DIR],
  ["js", JS_DIR],
] as const;

let warn: MockInstance<typeof console.warn>;

beforeEach(() => {
  resetUnnamedWarning();
  warn = vi.spyOn(console, "warn").mockImplementation(() => {});
});

afterEach(() => {
  warn.mockRestore();
  resetUnnamedWarning();
});

describe.each(FIXTURE_SETS)("viewFor %s fixtures", (_set, dir) => {
  it("has fixtures", () => {
    expect(cases(dir).length).toBeGreaterThan(0);
  });

  it.each(cases(dir))("%s gives the expected view for %s", (file, agent) => {
    const fixture = load(dir, file);
    const expected = fixture.views[agent];

    const view = viewFor(agent, toMessages(fixture.history), { label: labelOf(fixture) });

    expect(view.map(fieldsOf)).toEqual(toMessages(expected?.view ?? []).map(fieldsOf));
    expect(warn).toHaveBeenCalledTimes(expected?.warnings ?? -1);
  });

  it.each(cases(dir))("%s leaves its input unchanged for %s", (file, agent) => {
    const fixture = load(dir, file);
    const history = toMessages(fixture.history);
    const items = [...history];
    const before = structuredClone(history.map((m) => m.toDict()));

    const view = viewFor(agent, history, { label: labelOf(fixture) });

    expect(history.map((m) => m.toDict())).toEqual(before);
    expect(history).toHaveLength(items.length);
    history.forEach((message, i) => {
      expect(message).toBe(items[i]);
    });
    expect(view).not.toBe(history);
  });
});

describe("shared fixture source", () => {
  const source = readFileSync(new URL("SOURCE", SHARED_DIR), "utf8");

  function listedFiles(): string[] {
    const lines = source.split("\n");
    const start = lines.indexOf("files:");
    expect(start).toBeGreaterThanOrEqual(0);
    return lines
      .slice(start + 1)
      .filter((line) => line.trim() !== "")
      .map((line) => line.trim())
      .sort();
  }

  it("records the repository and the commit", () => {
    expect(source).toMatch(/^repository: https:\/\/github\.com\/gusevda\/agent-middleware$/m);
    expect(source).toMatch(/^commit: [0-9a-f]{40}$/m);
  });

  it("describes exactly the files in the shared fixture directory", () => {
    const files = readdirSync(SHARED_DIR)
      .filter((file) => file !== "SOURCE")
      .sort();

    expect(listedFiles().length).toBeGreaterThan(0);
    expect(files).toEqual(listedFiles());
  });
});

describe("viewFor", () => {
  it("passes a user message with a forged label through as the same instance", () => {
    const history = toMessages(load(SHARED_DIR, "forged_label.json").history);

    const view = viewFor("triage", history);

    expect(view[0]).toBe(history[0]);
    expect(HumanMessage.isInstance(view[0])).toBe(true);
  });

  it("keeps the originals and relabels into new messages", () => {
    const own = new AIMessage({ content: "Mine.", name: "triage", id: "a1" });
    const other = new AIMessage({
      content: "Theirs.",
      name: "billing",
      id: "a2",
      response_metadata: { x: 1 },
    });
    const user = new HumanMessage({ content: "Hi.", id: "h1" });

    const view = viewFor("triage", [user, own, other]);

    expect(view[0]).toBe(user);
    expect(view[1]).toBe(own);
    expect(view[2]).not.toBe(other);
    expect(AIMessage.isInstance(view[2])).toBe(true);
    expect(fieldsOf(view[2] as BaseMessage)).toEqual(
      fieldsOf(new AIMessage({ content: "[billing agent]: Theirs.", name: "billing", id: "a2" })),
    );
    expect(other.content).toBe("Theirs.");
  });

  it.each([
    ["string", "Hi.", "Hi."],
    ["string item", ["Hi."], "Hi."],
    ["string item and text", ["Hi ", { type: "text", text: "there." }], "Hi there."],
  ])("labels a text-only reply (%s) as a string", (_case, content, text) => {
    const message = new AIMessage({
      content: content as AIMessage["content"],
      name: "reports",
      id: "a1",
    });

    const view = viewFor("billing", [message]);

    expect(view.map(fieldsOf)).toEqual([
      fieldsOf(new AIMessage({ content: `[reports agent]: ${text}`, name: "reports", id: "a1" })),
    ]);
  });

  it("keeps reasoning blocks as copies and labels the text", () => {
    const reasoning = { type: "reasoning", reasoning: "Hm." };
    const message = new AIMessage({
      content: [reasoning, { type: "text", text: "Hi." }],
      name: "reports",
      id: "a1",
    });

    const [result] = viewFor("billing", [message]);

    expect(result?.content).toEqual([reasoning, { type: "text", text: "[reports agent]: Hi." }]);
    expect(Array.isArray(result?.content)).toBe(true);
    expect((result?.content as unknown[] | undefined)?.[0]).not.toBe(reasoning);
  });

  it.each([
    ["thinking only", [{ type: "thinking", thinking: "Hm.", signature: "s" }]],
    ["reasoning only", [{ type: "reasoning", reasoning: "Hm." }]],
    ["array type", [{ type: [] }]],
    ["object type", [{ type: { kind: "text" } }]],
    ["null type", [{ type: null }]],
    ["missing type", [{ text: "No type." }]],
    ["text and array type", [{ type: "text", text: "Hi." }, { type: [] }]],
    ["array text", [{ type: "text", text: [] }]],
    ["missing text", [{ type: "text" }]],
    ["number item", [{ type: "text", text: "Hi." }, 7]],
    ["empty string", ""],
    ["empty array", []],
  ])("passes a reply without text content (%s) through unchanged", (_case, content) => {
    for (const name of ["reports", undefined]) {
      const message = new AIMessage({
        content: content as AIMessage["content"],
        id: "a1",
        ...(name === undefined ? {} : { name }),
      });

      const view = viewFor("billing", [message]);

      expect(view).toHaveLength(1);
      expect(view[0]).toBe(message);
    }
    expect(warn).not.toHaveBeenCalled();
  });

  it("does not throw on tool call ids that are not strings", () => {
    const call = new AIMessage({ content: "", name: "reports", id: "a1" });
    (call as unknown as { tool_calls: unknown[] }).tool_calls = [
      { type: "tool_call", name: "chart", args: {}, id: [] },
      "not a call",
    ];
    (call as unknown as { invalid_tool_calls: unknown[] }).invalid_tool_calls = [
      { type: "invalid_tool_call", id: {} },
    ];
    const result = new ToolMessage({ content: "Done.", tool_call_id: "x", id: "t1" });
    (result as unknown as { tool_call_id: unknown }).tool_call_id = [];

    const view = viewFor("billing", [call, result]);

    expect(view).toHaveLength(1);
    expect(view[0]).toBe(result);
  });

  it("drops another agent's message with only invalid tool calls, and its results", () => {
    const call = new AIMessage({
      content: "Charting.",
      name: "reports",
      id: "a1",
      invalid_tool_calls: [{ type: "invalid_tool_call", name: "chart", args: "{", id: "c1" }],
    });
    const result = new ToolMessage({ content: "Bad args.", tool_call_id: "c1", id: "t1" });

    expect(viewFor("billing", [call, result])).toEqual([]);
  });

  it.each([undefined, "reports"])(
    "leaves a text-only reply once its view is stripped of thinking (name %s)",
    (name) => {
      const message = new AIMessage({
        content: [
          { type: "thinking", thinking: "Hm.", signature: "s" },
          { type: "text", text: "Refunded." },
          { type: "redacted_thinking", data: "opaque" },
        ],
        id: "a1",
        ...(name === undefined ? {} : { name }),
      });
      const who = name === undefined ? "another agent" : `${name} agent`;

      const view = stripThinking(viewFor("billing", [message]));

      expect(view.map((m) => m.content)).toEqual([[{ type: "text", text: `[${who}]: Refunded.` }]]);
    },
  );

  it("passes 'another agent' to a function label for an unnamed message", () => {
    const seen: [string, string][] = [];
    const label = (name: string, text: string) => {
      seen.push([name, text]);
      return `${name}: ${text}`;
    };

    viewFor("billing", [new AIMessage({ content: "Hi.", name: "model", id: "a1" })], { label });

    expect(seen).toEqual([["another agent", "Hi."]]);
  });

  it.each([
    ["an unknown string", "xml"],
    ["a number", 1],
    ["null", null],
    ["an object", {}],
  ])("throws TypeError for %s as label", (_case, label) => {
    expect(() => viewFor("billing", [], { label: label as unknown as Label })).toThrow(TypeError);
  });

  it("returns an empty array for an empty history", () => {
    expect(viewFor("billing", [])).toEqual([]);
  });
});

describe("viewFor unnamed warning", () => {
  it("names the agent and the message ids, never the content", () => {
    const secret = "card number 4111 1111 1111 1111";

    viewFor("billing", [new AIMessage({ content: secret, id: "msg-7" })]);

    expect(warn).toHaveBeenCalledTimes(1);
    const text = String(warn.mock.calls[0]?.[0]);
    expect(text).toContain("billing");
    expect(text).toContain("msg-7");
    expect(text).toContain("createAgent");
    expect(text).not.toContain(secret);
    expect(text).not.toContain("4111");
  });

  it("is emitted at most once per process", () => {
    for (let i = 0; i < 3; i += 1) {
      viewFor("billing", [new AIMessage({ content: "Hi.", id: `u${i}` })]);
      viewFor("triage", [new AIMessage({ content: "Hi.", name: "model", id: `m${i}` })]);
    }

    expect(warn).toHaveBeenCalledTimes(1);
  });

  it("is emitted once across separate copies of the module", async () => {
    // The ESM and CJS builds are separate module instances in one process; a second,
    // fresh instance of the source module stands in for the other build.
    vi.resetModules();
    const other = await import("../src/viewFor.js");
    expect(other.viewFor).not.toBe(viewFor);

    viewFor("billing", [new AIMessage({ content: "Hi.", id: "u1" })]);
    other.viewFor("billing", [new AIMessage({ content: "Hi.", id: "u2" })]);

    expect(warn).toHaveBeenCalledTimes(1);
  });

  it("treats a non-string message id as missing", () => {
    const secret = "nested secret 4111";
    const id = { nested: { value: secret } } as unknown as string;

    viewFor("billing", [new AIMessage({ content: "Hi.", id })]);

    expect(warn).toHaveBeenCalledTimes(1);
    const text = String(warn.mock.calls[0]?.[0]);
    expect(text).not.toContain(secret);
    expect(text).not.toContain("nested");
    expect(text).toContain("id undefined");
  });

  it("is not emitted for named or tool-call messages", () => {
    const history: BaseMessage[] = [
      new HumanMessage({ content: "Hi.", id: "h1" }),
      new AIMessage({ content: "Hello.", name: "triage", id: "a1" }),
      new AIMessage({
        content: "",
        id: "a2",
        tool_calls: [{ id: "c1", name: "transfer", args: {}, type: "tool_call" }],
      }),
      new ToolMessage({ content: "Done.", tool_call_id: "c1", id: "t1" }),
    ];

    const view = viewFor("billing", history);

    expect(warn).not.toHaveBeenCalled();
    expect(view).toHaveLength(2);
    expect(view[0]).toBe(history[0]);
    expect(view[1]?.content).toBe("[triage agent]: Hello.");
  });
});
