// A reply can finish before sending text. Each terminal state allows another turn.
const nextStates = new Map([
  ["idle", ["waiting"]],
  ["waiting", ["streaming", "stopping", "limited", "complete", "error"]],
  ["streaming", ["stopping", "limited", "complete", "error"]],
  ["stopping", ["stopped"]],
  ["stopped", ["waiting"]],
  ["limited", ["waiting"]],
  ["complete", ["waiting"]],
  ["error", ["waiting"]],
]);

export function canTransition(from, to) {
  const allowed = nextStates.get(from);
  return allowed !== undefined && allowed.includes(to);
}

export function transition(chat, next) {
  if (chat.state === next && nextStates.has(next)) return;
  if (!canTransition(chat.state, next)) {
    throw new Error(`Invalid chat transition from ${chat.state} to ${next}`);
  }
  chat.state = next;
}
