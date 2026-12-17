import { type AgentMiddleware, createMiddleware } from "langchain";

import { stripThinking } from "./stripThinking.js";

/** The `name` of the middleware that {@link stripThinkingMiddleware} returns. */
export const STRIP_THINKING_MIDDLEWARE_NAME = "StripThinkingMiddleware";

/**
 * Strip thinking blocks from every model call's messages.
 *
 * Only the request passed to the model changes: the agent's state keeps the original messages,
 * thinking included, and the handler's result is returned untouched. Errors from the handler
 * are not caught.
 *
 * Put it after any middleware that swaps the system message or tools (later in
 * `middleware: [...]` is closer to the model), so that thinking blocks bound to an earlier
 * system message and tool set are never sent again.
 */
export function stripThinkingMiddleware(): AgentMiddleware {
  return createMiddleware({
    name: STRIP_THINKING_MIDDLEWARE_NAME,
    wrapModelCall: (request, handler) =>
      handler({ ...request, messages: stripThinking(request.messages) }),
  });
}
