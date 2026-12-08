// Asks the local CampusCaption server which session to show. The endpoint only answers on this computer.
"use strict";

/** @returns {Promise<string|null>} the newest session id, null when there is none, undefined when the server is unreachable */
async function currentSession(server, fetchImpl = fetch) {
  try {
    const res = await fetchImpl(`${server.replace(/\/+$/, "")}/api/captions/overlay/current`, { signal: AbortSignal.timeout(1500) });
    if (!res.ok) return undefined;
    const data = await res.json();
    return typeof data.session_id === "string" ? data.session_id : null;
  } catch {
    return undefined;
  }
}

module.exports = { currentSession };
