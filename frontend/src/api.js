import { useCallback, useEffect, useRef, useState } from "react";

export async function api(path, { method = "GET", body } = {}) {
  const response = await fetch(`/api${path}`, {
    method,
    headers: { "X-Requested-With": "react", ...(body ? { "Content-Type": "application/json" } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    if (response.status === 401 && path !== "/login") window.dispatchEvent(new Event("ra-logout"));
    throw new Error(typeof data?.detail === "string" ? data.detail : `Request failed (${response.status})`);
  }
  return data;
}

/** Loads `path`; keeps the previous data on screen while the same path reloads. */
export function useApi(path) {
  const [state, setState] = useState({ path: null, data: null, error: null });
  const latest = useRef(0);
  const reload = useCallback(async () => {
    if (!path) return;
    const ticket = ++latest.current;
    try {
      const data = await api(path);
      if (ticket === latest.current) setState({ path, data, error: null });
    } catch (error) {
      if (ticket === latest.current) setState((s) => ({ path, data: s.path === path ? s.data : null, error: error.message }));
    }
  }, [path]);
  useEffect(() => { reload(); }, [reload]);
  const current = state.path === path;
  return { data: current ? state.data : null, error: current ? state.error : null, reload };
}
