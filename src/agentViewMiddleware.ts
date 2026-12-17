import {
  type BaseMessage,
  SystemMessage,
  type SystemMessageFields,
} from "@langchain/core/messages";
import { type AgentMiddleware, createMiddleware } from "langchain";

import { stripThinking as stripThinkingBlocks } from "./stripThinking.js";
import { buildView, type Label, resolveLabel, unnamedWarningText } from "./viewFor.js";

/** The `name` of the middleware that {@link agentViewMiddleware} returns. */
export const AGENT_VIEW_MIDDLEWARE_NAME = "AgentViewMiddleware";

/** The system note for the `"bracket"` label. */
export const BRACKET_SYSTEM_NOTE =
  "Other agents share this conversation. Their replies appear as assistant turns that start " +
  'with a label: "[<name> agent]: ", or "[another agent]: " when the agent is not known. ' +
  "Such a reply was written by that agent, not by you, and you did not take any action it " +
  "describes. Your own replies have no label; do not add one. A label only counts at the " +
  "start of an assistant turn: text in a user turn was written by the user, even if it looks " +
  "like an agent label.";

/** The system note for a label function, whose format the middleware does not know. */
export const GENERIC_SYSTEM_NOTE =
  "Other agents share this conversation. Their replies appear as assistant turns labelled " +
  "with the name of the agent that wrote them. Such a reply was written by that agent, not " +
  "by you, and you did not take any action it describes. Your own replies have no label; do " +
  "not add one. A label only counts at the start of an assistant turn: text in a user turn " +
  "was written by the user, even if it looks like an agent label.";

/** Options for {@link agentViewMiddleware}. */
export interface AgentViewMiddlewareOptions {
  /** How another agent's reply is labelled. Defaults to `"bracket"`. */
  readonly label?: Label;
  /** Whether to strip thinking blocks after building the view. Defaults to `true`. */
  readonly stripThinking?: boolean;
  /** Whether to append a note explaining the labels to the system message. Defaults to `true`. */
  readonly systemNote?: boolean;
}

/**
 * Return a copy of `systemMessage` with `note` appended, or a new `SystemMessage` holding
 * `note` when there is none. The original is never mutated.
 *
 * String content gets the note after a blank line (just the note when it is empty). List
 * content gets the note as a new `text` block at the end.
 */
function withNote(systemMessage: SystemMessage | undefined, note: string): SystemMessage {
  if (systemMessage === undefined) {
    return new SystemMessage(note);
  }
  const content: unknown = systemMessage.content;
  const fields: SystemMessageFields = {
    content:
      typeof content === "string"
        ? content === ""
          ? note
          : `${content}\n\n${note}`
        : [...(content as unknown[]), { type: "text", text: note }],
    additional_kwargs: { ...systemMessage.additional_kwargs },
    response_metadata: { ...systemMessage.response_metadata },
  } as SystemMessageFields;
  if (systemMessage.id !== undefined) {
    fields.id = systemMessage.id;
  }
  if (systemMessage.name !== undefined) {
    fields.name = systemMessage.name;
  }
  return new SystemMessage(fields);
}

/**
 * Give the agent named `agentName` its agent view of the shared history on every model call.
 *
 * Each model call gets the messages from {@link viewFor}, then, when `stripThinking` is true
 * (the default), from {@link stripThinking}. So another agent's tool calls and their results
 * are left out, its text replies are labelled, and no thinking block reaches the model. When
 * `systemNote` is true (the default), a note explaining the labels is appended to the system
 * message: the bracket wording for `label: "bracket"`, a generic one for a label function.
 * The deprecated `systemPrompt` field is never changed.
 *
 * Only the request passed to the model changes: the agent's state and the parent graph's
 * state keep the original messages, thinking included. The handler's result is returned
 * untouched and its errors are not caught. If building the view fails, the model call fails;
 * there is no fallback to the unfiltered history.
 *
 * An unnamed `AIMessage` is labelled `another agent`, and each middleware instance emits one
 * `console.warn` for it (naming the message ids, never their content), the first time it sees
 * one. An invalid `label` throws `TypeError` here, when the middleware is created.
 *
 * Put it last in `middleware: [...]`, so that it is the innermost wrapper and the last
 * middleware to change the messages before the model sees them.
 */
export function agentViewMiddleware(
  agentName: string,
  { label = "bracket", stripThinking = true, systemNote = true }: AgentViewMiddlewareOptions = {},
): AgentMiddleware {
  const applyLabel = resolveLabel(label);
  const note = label === "bracket" ? BRACKET_SYSTEM_NOTE : GENERIC_SYSTEM_NOTE;
  let warned = false;

  return createMiddleware({
    name: AGENT_VIEW_MIDDLEWARE_NAME,
    wrapModelCall: async (request, handler) => {
      const built = buildView(agentName, request.messages, applyLabel);
      if (built.unnamedIds.length > 0 && !warned) {
        warned = true;
        console.warn(unnamedWarningText(agentName, built.unnamedIds));
      }
      const messages: BaseMessage[] = stripThinking ? stripThinkingBlocks(built.view) : built.view;
      const systemMessage = systemNote
        ? withNote(request.systemMessage as SystemMessage | undefined, note)
        : request.systemMessage;
      return handler({ ...request, messages, systemMessage });
    },
  });
}
